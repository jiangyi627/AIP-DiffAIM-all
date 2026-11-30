import os
import sys
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DConditionModel

DIFFAIM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "DiffAIM"))
if DIFFAIM_ROOT not in sys.path:
    sys.path.insert(0, DIFFAIM_ROOT)

from config import get_args
from utils.attentionControl import AttentionStore, register_attention_control
from utils.proxy_channels import (
    T1_Clean,
    T2_LightPurifyBPDA,
    T3_HeavyPurifyBPDA,
    T4_GeomJpegSTE,
    bypass_attention_control,
)
from utils.saddle_game import (
    FixedShareMWU,
    compute_branch_utility_and_grad,
    one_way_lpips_project,
    pcgrad_aggregate,
    precompute_fr_anchors,
)


class _MockLatentDist:
    def __init__(self, z: torch.Tensor):
        self._z = z

    def mode(self) -> torch.Tensor:
        return self._z


class _MockVAE(nn.Module):
    def __init__(self, out_scale: float = 1.0, out_shift: float = 0.0):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.out_scale = out_scale
        self.out_shift = out_shift

    def encode(self, x: torch.Tensor):
        z = F.avg_pool2d(x, kernel_size=8, stride=8)
        z = z.repeat(1, 2, 1, 1)[:, :4, :, :]
        return SimpleNamespace(latent_dist=_MockLatentDist(z))

    def decode(self, z: torch.Tensor):
        x = F.interpolate(z[:, :3, :, :], scale_factor=8, mode="bilinear", align_corners=False)
        sample = x * self.out_scale + self.out_shift
        return SimpleNamespace(sample=sample)


class _MockScheduler:
    def __init__(self, num_train_timesteps: int = 1000):
        betas = torch.linspace(1e-4, 2e-2, num_train_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)


class _MockUNet(nn.Module):
    def __init__(self, controller=None):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, kernel_size=1)
        self.controller = controller
        self.last_timestep = None

    def forward(self, z_t: torch.Tensor, timestep=None, encoder_hidden_states=None):
        self.last_timestep = int(timestep) if not isinstance(timestep, torch.Tensor) else int(timestep.item())
        if self.controller is not None and not getattr(self.controller, "paused", False):
            self.controller.record_call()
        return SimpleNamespace(sample=self.conv(z_t))


class _MockAttentionStoreCounter:
    def __init__(self):
        self.call_count = 0
        self.paused = False

    def record_call(self):
        self.call_count += 1


class _MockFRModel(nn.Module):
    def __init__(self, embed_dim: int = 16, constant_mode: bool = False):
        super().__init__()
        self.constant_mode = constant_mode
        self.proj = nn.Linear(3, embed_dim, bias=False)
        with torch.no_grad():
            eye = torch.eye(embed_dim, 3)
            self.proj.weight.copy_(eye)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.constant_mode:
            base = torch.ones((x.shape[0], 16), device=x.device, dtype=x.dtype)
            return base + 0.0 * x.sum()
        pooled = x.mean(dim=(-2, -1))
        return self.proj(pooled)


class _MockLPIPS(nn.Module):
    def __init__(self, scale: float = 1.0, constant_val: float = None):
        super().__init__()
        self.scale = scale
        self.constant_val = constant_val

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.constant_val is not None:
            return torch.full((x.shape[0], 1, 1, 1), self.constant_val, device=x.device, dtype=x.dtype) + 0.0 * x.sum()
        return self.scale * ((x - y) ** 2).mean(dim=(1, 2, 3), keepdim=True)


class TestSaddleGameUnit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def _build_mock_ldm(self, out_scale: float = 1.0, out_shift: float = 0.0, controller=None):
        vae = _MockVAE(out_scale=out_scale, out_shift=out_shift)
        unet = _MockUNet(controller=controller)
        scheduler = _MockScheduler()
        uncond_emb = torch.zeros(1, 4, 32, dtype=torch.float32)
        return SimpleNamespace(vae=vae, unet=unet, scheduler=scheduler), uncond_emb

    def test_config_defaults_and_new_flags(self):
        args = get_args([])
        self.assertEqual(args.mode, "diffaim")
        self.assertAlmostEqual(args.lambda_src, 1.5)
        self.assertAlmostEqual(args.tau_tgt, 0.75)
        self.assertAlmostEqual(args.tau_src, -0.05)
        self.assertAlmostEqual(args.eta_q, 0.10)
        self.assertAlmostEqual(args.gamma_fs, 0.05)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.log_q_path, "")
        # Original weights preserved
        self.assertEqual(args.id_loss_weight, 1)
        self.assertEqual(args.semantic_loss_weight, 2)
        self.assertAlmostEqual(args.structural_loss_weight, 0.1)
        self.assertEqual(args.lpips_loss_weight, 8)
        self.assertAlmostEqual(args.lpips_eps, 0.01)

    def test_four_branches_range_and_finiteness_512(self):
        ldm, uncond_emb = self._build_mock_ldm(out_scale=3.0, out_shift=0.5)
        branches = [
            T1_Clean(diversity_prob=1.0),
            T2_LightPurifyBPDA(ldm, uncond_embedding=uncond_emb),
            T3_HeavyPurifyBPDA(ldm, uncond_embedding=uncond_emb),
            T4_GeomJpegSTE(),
        ]
        x = torch.rand(1, 3, 512, 512) * 2.0 - 1.0
        x[0, :, :32, :32] = 1.0
        x[0, :, -32:, -32:] = -1.0

        for idx, branch in enumerate(branches):
            with self.subTest(branch=idx + 1):
                out = branch(x)
                self.assertEqual(tuple(out.shape), (1, 3, 512, 512))
                self.assertTrue(torch.isfinite(out).all().item())
                self.assertGreaterEqual(float(out.min().item()), -1.0)
                self.assertLessEqual(float(out.max().item()), 1.0)

    def test_t2_t3_identity_bpda_and_timestep_bounds(self):
        ldm, uncond_emb = self._build_mock_ldm(out_scale=1.5, out_shift=0.0)
        t2 = T2_LightPurifyBPDA(ldm, uncond_embedding=uncond_emb)
        t3 = T3_HeavyPurifyBPDA(ldm, uncond_embedding=uncond_emb)

        x = (torch.rand(1, 3, 512, 512) * 2.0 - 1.0).detach().requires_grad_(True)
        x_edge = torch.ones(1, 3, 512, 512, requires_grad=True)
        upstream = torch.randn(1, 3, 512, 512)

        for _ in range(5):
            if x.grad is not None:
                x.grad.zero_()
            y2 = t2(x)
            self.assertGreaterEqual(t2.last_t_proxy, 50)
            self.assertLessEqual(t2.last_t_proxy, 75)
            (y2 * upstream).sum().backward()
            self.assertTrue(torch.allclose(x.grad, upstream, atol=1e-6))

            if x.grad is not None:
                x.grad.zero_()
            y3 = t3(x)
            self.assertGreaterEqual(t3.last_t_proxy, 100)
            self.assertLessEqual(t3.last_t_proxy, 150)
            (y3 * upstream).sum().backward()
            self.assertTrue(torch.allclose(x.grad, upstream, atol=1e-6))

        # Verify identity gradient even at exact +-1.0 boundary
        y2_edge = t2(x_edge)
        (y2_edge * upstream).sum().backward()
        self.assertTrue(torch.allclose(x_edge.grad, upstream, atol=1e-6))

    def test_t2_t3_zero_attention_store_pollution(self):
        # 1) Real diffusers UNet + real AttentionStore registered via register_attention_control
        tiny_unet = UNet2DConditionModel(
            sample_size=16,
            in_channels=4,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(32, 64),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=32,
            attention_head_dim=8,
        )

        class _TinyVAE(nn.Module):
            def encode(self, x):
                z = F.avg_pool2d(x, kernel_size=32, stride=32).repeat(1, 2, 1, 1)[:, :4, :, :]
                return SimpleNamespace(latent_dist=_MockLatentDist(z))

            def decode(self, z):
                x = F.interpolate(z[:, :3, :, :], size=(512, 512), mode="bilinear", align_corners=False)
                return SimpleNamespace(sample=x)

        ldm_real = SimpleNamespace(unet=tiny_unet, vae=_TinyVAE(), scheduler=_MockScheduler())
        controller = AttentionStore()
        register_attention_control(ldm_real, controller)
        controller.reset()

        uncond_emb = torch.zeros(1, 4, 32)
        t2 = T2_LightPurifyBPDA(ldm_real, uncond_embedding=uncond_emb, controller=controller)
        t3 = T3_HeavyPurifyBPDA(ldm_real, uncond_embedding=uncond_emb, controller=controller)

        x = torch.randn(1, 3, 512, 512).clamp(-1.0, 1.0)
        _ = t2(x)
        _ = t3(x)

        total_step_entries = sum(len(v) for v in controller.step_store.values())
        self.assertEqual(total_step_entries, 0)
        self.assertEqual(controller.attention_store, {})
        self.assertEqual(controller.cur_att_layer, 0)
        self.assertEqual(controller.cur_step, 0)
        self.assertEqual(controller.loss, 0)
        self.assertIsNone(controller.middle_feature)

        # Main-path batch=2 UNet forward must still work normally after proxy calls
        main_latents = torch.randn(2, 4, 16, 16, requires_grad=True)
        _ = tiny_unet(main_latents, timestep=50, encoder_hidden_states=uncond_emb).sample
        self.assertIsNotNone(controller.middle_feature)
        self.assertEqual(controller.cur_att_layer, controller.num_att_layers)
        self.assertGreater(float(controller.loss.item()), 0.0)
        # Second UNet pass (CFG cond pass under LOW_RESOURCE=True) flushes step_store -> attention_store
        _ = tiny_unet(main_latents, timestep=50, encoder_hidden_states=uncond_emb).sample
        self.assertGreater(sum(len(v) for v in controller.attention_store.values()), 0)

        # 2) Mock AttentionStore + custom forward hook counter
        mock_store = _MockAttentionStoreCounter()
        ldm_mock, mock_emb = self._build_mock_ldm(controller=mock_store)
        hook_calls = {"count": 0}
        ldm_mock.unet.register_forward_hook(lambda m, i, o: hook_calls.__setitem__("count", hook_calls["count"] + 1))

        t2_mock = T2_LightPurifyBPDA(ldm_mock, uncond_embedding=mock_emb, controller=mock_store)
        t3_mock = T3_HeavyPurifyBPDA(ldm_mock, uncond_embedding=mock_emb, controller=mock_store)
        _ = t2_mock(x)
        _ = t3_mock(x)
        self.assertEqual(mock_store.call_count, 0)
        self.assertEqual(hook_calls["count"], 0)

        # Hooks are restored after proxy forward
        _ = ldm_mock.unet(torch.randn(1, 4, 16, 16), timestep=10, encoder_hidden_states=mock_emb)
        self.assertEqual(mock_store.call_count, 1)
        self.assertEqual(hook_calls["count"], 1)

    def test_t4_non_identity_and_spatial_transpose_jacobian(self):
        t4 = T4_GeomJpegSTE()
        x = torch.zeros(1, 3, 512, 512, dtype=torch.float32, requires_grad=True)
        y = t4(x)

        # Put localized impulse only in bottom-right corner of output
        upstream = torch.zeros_like(y)
        upstream[:, :, -16:, -16:] = 1.0
        (y * upstream).sum().backward()

        grad = x.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all().item())
        self.assertFalse(torch.allclose(grad, upstream))
        self.assertGreater(float(grad.abs().sum().item()), 0.0)

        dy, dx, crop_h, crop_w = t4.last_crop_box
        # Pixels outside crop box must receive exact zero gradient
        if dy > 0:
            self.assertEqual(float(grad[:, :, :dy, :].abs().max().item()), 0.0)
        if dx > 0:
            self.assertEqual(float(grad[:, :, :, :dx].abs().max().item()), 0.0)
        if dy + crop_h < 512:
            self.assertEqual(float(grad[:, :, dy + crop_h:, :].abs().max().item()), 0.0)
        if dx + crop_w < 512:
            self.assertEqual(float(grad[:, :, :, dx + crop_w:].abs().max().item()), 0.0)
        # Top-left region of crop should also be zero when upstream impulse is solely at bottom-right
        self.assertEqual(float(grad[:, :, dy:dy + crop_h // 2, dx:dx + crop_w // 2].abs().max().item()), 0.0)
        self.assertGreater(float(grad[:, :, dy + crop_h - 32:dy + crop_h, dx + crop_w - 32:dx + crop_w].abs().sum().item()), 0.0)

    def test_zero_gradient_pcgrad_and_one_way_lpips_project(self):
        shape = (1, 3, 32, 32)
        g_zero = torch.zeros(shape)
        g_pos = torch.ones(shape)
        g_neg = -2.0 * torch.ones(shape)
        q = torch.tensor([0.25, 0.25, 0.25, 0.25])

        # All-zero gradients
        atk_all_zero = pcgrad_aggregate([g_zero, g_zero, g_zero, g_zero], q, perm_seed=42)
        self.assertTrue(torch.isfinite(atk_all_zero).all().item())
        self.assertEqual(float(atk_all_zero.abs().max().item()), 0.0)

        # Mixed zero + conflicting gradients
        atk_mixed = pcgrad_aggregate([g_zero, g_pos, g_neg, g_zero], q, perm_seed=1043)
        self.assertTrue(torch.isfinite(atk_mixed).all().item())

        img_leaf = torch.zeros(shape, requires_grad=True)
        src_img = torch.zeros(shape)

        # Dead zone (d <= 0.01): g_img == id_weight * g_atk and hinge == 0.0
        lpips_dead = _MockLPIPS(constant_val=0.005)
        g_img_dead, hinge_dead = one_way_lpips_project(
            g_pos, img_leaf, src_img, lpips_dead, lpips_eps=0.01, id_weight=1.0, lpips_weight=8.0, return_stats=True
        )
        self.assertEqual(hinge_dead, 0.0)
        self.assertTrue(torch.allclose(g_img_dead, g_pos))

        # Outside dead zone with zero LPIPS gradient (no div-by-zero)
        lpips_const_high = _MockLPIPS(constant_val=0.05)
        g_img_zero_lpips = one_way_lpips_project(
            g_zero, img_leaf, src_img, lpips_const_high, lpips_eps=0.01, id_weight=1.0, lpips_weight=8.0
        )
        self.assertTrue(torch.isfinite(g_img_zero_lpips).all().item())
        self.assertEqual(float(g_img_zero_lpips.abs().max().item()), 0.0)

        # Outside dead zone with conflicting g_atk and g_lpips: orthogonal projection removes conflict
        img_shifted = torch.full(shape, 0.5, requires_grad=True)
        lpips_quad = _MockLPIPS(scale=1.0)
        g_atk_conflict = torch.ones(shape)  # moves further away from src=0, conflicting with g_lpips < 0
        g_img_proj, hinge_val = one_way_lpips_project(
            g_atk_conflict,
            img_shifted,
            src_img,
            lpips_quad,
            lpips_eps=0.01,
            id_weight=1.0,
            lpips_weight=8.0,
            return_stats=True,
        )
        self.assertTrue(torch.isfinite(g_img_proj).all().item())
        self.assertGreater(hinge_val, 0.0)
        # Since g_atk_conflict and g_lpips are collinear and opposite, g_atk' == 0, so g_img == 8.0 * g_lpips (< 0)
        self.assertLess(float(g_img_proj.mean().item()), 0.0)

    def test_branch_utility_bounds_mwu_and_vjp_sign(self):
        surrogate_models = {
            "IRSE50": _MockFRModel(),
            "FaceNet": _MockFRModel(),
            "MobileFace": _MockFRModel(),
        }
        src_img = torch.full((1, 3, 64, 64), -0.5)
        tgt_img = torch.full((1, 3, 64, 64), 0.5)
        anchors = precompute_fr_anchors(surrogate_models, src_img, tgt_img)

        img_leaf = torch.zeros((1, 3, 64, 64), requires_grad=True)
        ell_m, g_m = compute_branch_utility_and_grad(
            img_leaf,
            lambda z: z,
            surrogate_models,
            anchors,
            lambda_src=1.5,
            tau_tgt=0.75,
            tau_src=-0.05,
        )
        self.assertGreaterEqual(float(ell_m.item()), -2.500 - 1e-6)
        self.assertLessEqual(float(ell_m.item()), 0.825 + 1e-6)
        self.assertTrue(torch.isfinite(g_m).all().item())

        # Saturated / constant FR model returns bounded utility and zero gradient without error
        const_models = {"IRSE50": _MockFRModel(constant_mode=True)}
        const_anchors = precompute_fr_anchors(const_models, src_img, tgt_img)
        ell_const, g_const = compute_branch_utility_and_grad(img_leaf, lambda z: z, const_models, const_anchors)
        self.assertTrue(torch.isfinite(ell_const).item())
        self.assertEqual(float(g_const.abs().max().item()), 0.0)

        # FixedShareMWU warm-start and simplex floor >= gamma / M
        mwu = FixedShareMWU(M=4, eta_q=0.10, gamma=0.05)
        q1 = mwu.update([0.5, 0.2, -1.8, 0.1])
        self.assertAlmostEqual(float(q1.sum().item()), 1.0, places=6)
        self.assertGreaterEqual(float(q1.min().item()), 0.05 / 4.0 - 1e-7)
        self.assertEqual(int(torch.argmax(q1).item()), 2)  # lowest utility gets highest adversary mass
        q2 = mwu.update([0.5, 0.2, -1.8, 0.1])
        self.assertGreater(float(q2[2].item()), float(q1[2].item()))
        self.assertEqual(mwu.step_count, 2)
        self.assertGreater(mwu.entropy(), 0.0)

        # Verify J_latent single-VJP sign alignment
        xt_adv = torch.zeros((1, 4, 8, 8), requires_grad=True)
        img = xt_adv[:, :3, :, :] * 2.0
        g_img = torch.ones_like(img)
        semantic_loss = (xt_adv[:, 3, :, :] ** 2).sum()
        structural_loss = (xt_adv[:, 0, :, :] ** 2).sum()
        J_latent = (img * g_img.detach()).sum() + semantic_loss * 2.0 - structural_loss * 0.1
        grad_xt = torch.autograd.grad(J_latent, xt_adv)[0]
        # Channel 0 has +2*g_img (positive) - 0.1*2*xt(=0) > 0, channel 3 increases semantic_loss
        self.assertTrue(torch.allclose(grad_xt[:, :3, :, :], torch.full((1, 3, 8, 8), 2.0)))
        self.assertTrue(torch.allclose(grad_xt[:, 3:, :, :], torch.zeros((1, 1, 8, 8))))

    def test_bypass_attention_control_restores_forwards_and_hooks(self):
        class _Leaf(nn.Module):
            def forward(self, x):
                return x + 1.0

        class _Tree(nn.Module):
            def __init__(self):
                super().__init__()
                self.child_a = _Leaf()
                self.child_b = _Leaf()

            def forward(self, x):
                return self.child_b(self.child_a(x))

        tree = _Tree()
        custom_forward = lambda x: x * 2.0
        tree.child_a.forward = custom_forward

        hook_fn_a = lambda m, inp, out: None
        hook_fn_b = lambda m, inp, out: None
        tree.child_a.register_forward_hook(hook_fn_a)
        tree.child_b.register_forward_hook(hook_fn_b)

        orig_hooks_a = dict(tree.child_a._forward_hooks)
        orig_hooks_b = dict(tree.child_b._forward_hooks)

        # Normal enter/exit
        with bypass_attention_control(tree):
            self.assertNotIn("forward", tree.child_a.__dict__)
            self.assertEqual(len(tree.child_a._forward_hooks), 0)
            self.assertEqual(len(tree.child_b._forward_hooks), 0)

        self.assertIn("forward", tree.child_a.__dict__)
        self.assertIs(tree.child_a.__dict__["forward"], custom_forward)
        self.assertEqual(dict(tree.child_a._forward_hooks), orig_hooks_a)
        self.assertEqual(dict(tree.child_b._forward_hooks), orig_hooks_b)

        # Exception inside context still restores
        with self.assertRaises(RuntimeError):
            with bypass_attention_control(tree):
                self.assertNotIn("forward", tree.child_a.__dict__)
                self.assertEqual(len(tree.child_a._forward_hooks), 0)
                self.assertEqual(len(tree.child_b._forward_hooks), 0)
                raise RuntimeError("boom")

        self.assertIn("forward", tree.child_a.__dict__)
        self.assertIs(tree.child_a.__dict__["forward"], custom_forward)
        self.assertEqual(dict(tree.child_a._forward_hooks), orig_hooks_a)
        self.assertEqual(dict(tree.child_b._forward_hooks), orig_hooks_b)


if __name__ == "__main__":
    unittest.main()
