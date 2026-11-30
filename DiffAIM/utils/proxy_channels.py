from contextlib import contextmanager
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


_JPEG_LUMA_QUANT_TABLE = [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
]

_JPEG_CHROMA_QUANT_TABLE = [
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
]


def _build_dct_matrix(n: int = 8) -> torch.Tensor:
    """Build orthonormal 1D DCT-II matrix of size (n, n)."""
    mat = torch.zeros((n, n), dtype=torch.float32)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return mat


@contextmanager
def bypass_attention_control(unet, controller=None):
    """Temporarily disable AttentionStore instance forwards and hooks on UNet."""
    saved_instance_forwards = []
    saved_hooks = []

    modules = list(unet.modules()) if hasattr(unet, "modules") else [unet]
    for module in modules:
        if "forward" in module.__dict__ and hasattr(type(module), "forward"):
            saved_instance_forwards.append((module, module.__dict__.pop("forward")))
        hooks = getattr(module, "_forward_hooks", None)
        if hooks:
            saved_hooks.append((module, dict(hooks)))
            hooks.clear()

    ctrl = controller if controller is not None else getattr(unet, "controller", None)
    saved_ctrl = {}
    had_paused = False
    old_paused = None

    if ctrl is not None:
        for attr_name, noop in (
            ("forward", lambda attn, *args, **kwargs: attn),
            ("_advance_layer_counter", lambda *args, **kwargs: None),
        ):
            if attr_name in ctrl.__dict__:
                saved_ctrl[attr_name] = (True, ctrl.__dict__[attr_name])
            else:
                saved_ctrl[attr_name] = (False, None)
            ctrl.__dict__[attr_name] = noop
        if hasattr(ctrl, "paused"):
            had_paused = True
            old_paused = ctrl.paused
            ctrl.paused = True

    try:
        yield
    finally:
        if ctrl is not None:
            for attr_name, (existed, old_val) in saved_ctrl.items():
                if existed:
                    ctrl.__dict__[attr_name] = old_val
                else:
                    ctrl.__dict__.pop(attr_name, None)
            if had_paused:
                ctrl.paused = old_paused

        for module, hooks_dict in saved_hooks:
            module._forward_hooks.update(hooks_dict)
        for module, fn in saved_instance_forwards:
            module.__dict__["forward"] = fn


class _IdentityBPDA(torch.autograd.Function):
    """Forward returns purified clamped output; backward passes identity gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, purified: torch.Tensor) -> torch.Tensor:
        return purified.clamp(-1.0, 1.0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class T1_Clean(nn.Module):
    """Clean anchor branch preserving lightweight input_diversity without diversity=5 loop."""

    def __init__(self, resize_rate: float = 0.9, diversity_prob: float = 0.5):
        super().__init__()
        self.resize_rate = resize_rate
        self.diversity_prob = diversity_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() >= self.diversity_prob:
            return x.clamp(-1.0, 1.0)

        img_size = x.shape[-1]
        img_resize = int(img_size * self.resize_rate)
        low, high = (img_resize, img_size) if self.resize_rate < 1 else (img_size, img_resize)

        rnd_size = int(torch.randint(low=low, high=high + 1, size=(1,)).item())
        rescaled = F.interpolate(x, size=[rnd_size, rnd_size], mode="bilinear", align_corners=False)

        h_rem = img_size - rnd_size
        w_rem = img_size - rnd_size
        pad_top = int(torch.randint(low=0, high=h_rem + 1, size=(1,)).item())
        pad_left = int(torch.randint(low=0, high=w_rem + 1, size=(1,)).item())
        pad_bottom = h_rem - pad_top
        pad_right = w_rem - pad_left

        padded = F.pad(rescaled, [pad_left, pad_right, pad_top, pad_bottom], value=0.0)
        return padded.clamp(-1.0, 1.0)


class _LatentPurifyBPDA(nn.Module):
    """Single-step latent UNet purification proxy with no_grad forward and identity BPDA."""

    def __init__(
        self,
        ldm,
        t_min: int,
        t_max: int,
        uncond_embedding: Optional[torch.Tensor] = None,
        controller=None,
        vae_scale: float = 0.18215,
    ):
        super().__init__()
        self.ldm = ldm
        self.t_min = int(t_min)
        self.t_max = int(t_max)
        self.uncond_embedding = uncond_embedding
        self.controller = controller
        self.vae_scale = float(vae_scale)
        self.last_t_proxy: Optional[int] = None

    @staticmethod
    def _module_dtype(module, fallback_dtype: torch.dtype) -> torch.dtype:
        if hasattr(module, "parameters"):
            for param in module.parameters():
                return param.dtype
        return fallback_dtype

    def _get_uncond_embedding(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.uncond_embedding is None:
            tokenizer = getattr(self.ldm, "tokenizer", None)
            text_encoder = getattr(self.ldm, "text_encoder", None)
            if tokenizer is not None and text_encoder is not None:
                text_input = tokenizer(
                    "",
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                self.uncond_embedding = text_encoder(text_input.input_ids.to(device))[0].detach()

        if self.uncond_embedding is None:
            return None

        emb = self.uncond_embedding.to(device=device, dtype=dtype)
        if emb.shape[0] == 1 and batch_size > 1:
            emb = emb.expand(batch_size, -1, -1)
        return emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x_in = x.clamp(-1.0, 1.0)
            vae_dtype = self._module_dtype(self.ldm.vae, x_in.dtype)
            unet_dtype = self._module_dtype(self.ldm.unet, x_in.dtype)

            enc_out = self.ldm.vae.encode(x_in.to(dtype=vae_dtype))
            if hasattr(enc_out, "latent_dist"):
                z0 = enc_out.latent_dist.mode() * self.vae_scale
            else:
                z0 = enc_out * self.vae_scale
            z0 = z0.to(dtype=x.dtype)

            t_proxy = int(torch.randint(self.t_min, self.t_max + 1, (1,)).item())
            self.last_t_proxy = t_proxy

            alphas_cumprod = self.ldm.scheduler.alphas_cumprod.to(device=z0.device, dtype=z0.dtype)
            alpha_bar = alphas_cumprod[t_proxy]
            sqrt_alpha_bar = alpha_bar.sqrt()
            sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).clamp(min=0.0).sqrt()

            eps_noise = torch.randn_like(z0)
            z_t = sqrt_alpha_bar * z0 + sqrt_one_minus_alpha_bar * eps_noise

            enc_states = self._get_uncond_embedding(z_t.shape[0], z_t.device, unet_dtype)
            with bypass_attention_control(self.ldm.unet, self.controller):
                unet_out = self.ldm.unet(
                    z_t.to(dtype=unet_dtype),
                    timestep=t_proxy,
                    encoder_hidden_states=enc_states,
                )

            noise_pred = unet_out.sample if hasattr(unet_out, "sample") else unet_out
            noise_pred = noise_pred.to(device=z_t.device, dtype=z_t.dtype)

            pred_z0 = (z_t - sqrt_one_minus_alpha_bar * noise_pred) / sqrt_alpha_bar.clamp(min=1e-6)
            dec_out = self.ldm.vae.decode((pred_z0 / self.vae_scale).to(dtype=vae_dtype))
            purified = dec_out.sample if hasattr(dec_out, "sample") else dec_out
            purified = purified.to(device=x.device, dtype=x.dtype).clamp(-1.0, 1.0)

        return _IdentityBPDA.apply(x, purified)


class T2_LightPurifyBPDA(_LatentPurifyBPDA):
    """Light manifold purification proxy (t_proxy in [50, 75]) with identity BPDA."""

    def __init__(
        self,
        ldm,
        uncond_embedding: Optional[torch.Tensor] = None,
        controller=None,
        t_min: int = 50,
        t_max: int = 75,
        vae_scale: float = 0.18215,
    ):
        super().__init__(
            ldm=ldm,
            t_min=t_min,
            t_max=t_max,
            uncond_embedding=uncond_embedding,
            controller=controller,
            vae_scale=vae_scale,
        )


class T3_HeavyPurifyBPDA(_LatentPurifyBPDA):
    """Heavy manifold purification proxy (t_proxy in [100, 150]) with identity BPDA."""

    def __init__(
        self,
        ldm,
        uncond_embedding: Optional[torch.Tensor] = None,
        controller=None,
        t_min: int = 100,
        t_max: int = 150,
        vae_scale: float = 0.18215,
    ):
        super().__init__(
            ldm=ldm,
            t_min=t_min,
            t_max=t_max,
            uncond_embedding=uncond_embedding,
            controller=controller,
            vae_scale=vae_scale,
        )


class T4_GeomJpegSTE(nn.Module):
    """Center-biased geometric crop/resize (exact Jacobian) + differentiable JPEG (STE round)."""

    def __init__(
        self,
        scale_min: float = 0.85,
        scale_max: float = 0.95,
        qf_min: float = 25.0,
        qf_max: float = 50.0,
    ):
        super().__init__()
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.qf_min = float(qf_min)
        self.qf_max = float(qf_max)

        self.register_buffer("dct_mat", _build_dct_matrix(8))
        self.register_buffer("q_y_base", torch.tensor(_JPEG_LUMA_QUANT_TABLE, dtype=torch.float32))
        self.register_buffer("q_c_base", torch.tensor(_JPEG_CHROMA_QUANT_TABLE, dtype=torch.float32))

        self.last_crop_box = None
        self.last_qf: Optional[float] = None

    def _center_biased_crop_resize(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        alpha = float(torch.empty(1).uniform_(self.scale_min, self.scale_max).item())
        crop_h = max(1, min(h, int(math.floor(alpha * h))))
        crop_w = max(1, min(w, int(math.floor(alpha * w))))

        dy_low = int(math.floor(0.25 * (h - crop_h)))
        dy_high = int(math.ceil(0.75 * (h - crop_h)))
        dx_low = int(math.floor(0.25 * (w - crop_w)))
        dx_high = int(math.ceil(0.75 * (w - crop_w)))

        dy = int(torch.randint(dy_low, dy_high + 1, (1,)).item())
        dx = int(torch.randint(dx_low, dx_high + 1, (1,)).item())
        self.last_crop_box = (dy, dx, crop_h, crop_w)

        cropped = x[:, :, dy:dy + crop_h, dx:dx + crop_w]
        return F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)

    def _differentiable_jpeg(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        dtype = x.dtype
        device = x.device

        u = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
        rgb = u * 255.0

        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            rgb = F.pad(rgb, (0, pad_w, 0, pad_h), mode="reflect")
        h_pad, w_pad = rgb.shape[-2], rgb.shape[-1]

        r, g, ch_b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        y_ch = 0.299000 * r + 0.587000 * g + 0.114000 * ch_b
        cb_ch = -0.168736 * r - 0.331264 * g + 0.500000 * ch_b + 128.0
        cr_ch = 0.500000 * r - 0.418688 * g - 0.081312 * ch_b + 128.0
        ycbcr = torch.stack([y_ch, cb_ch, cr_ch], dim=1) - 128.0

        n_h = h_pad // 8
        n_w = w_pad // 8
        blocks = ycbcr.view(b, 3, n_h, 8, n_w, 8).permute(0, 1, 2, 4, 3, 5).contiguous()

        c_mat = self.dct_mat.to(device=device, dtype=dtype)
        dct_blocks = c_mat @ blocks @ c_mat.t()

        qf = float(torch.empty(1).uniform_(self.qf_min, self.qf_max).item())
        self.last_qf = qf
        scale = 5000.0 / qf if qf < 50.0 else 200.0 - 2.0 * qf
        q_y = torch.floor((self.q_y_base.to(device=device, dtype=dtype) * scale + 50.0) / 100.0).clamp(1.0, 255.0)
        q_c = torch.floor((self.q_c_base.to(device=device, dtype=dtype) * scale + 50.0) / 100.0).clamp(1.0, 255.0)
        q_table = torch.stack([q_y, q_c, q_c], dim=0).view(1, 3, 1, 1, 8, 8)

        z = dct_blocks / q_table
        z_hat = z + (torch.round(z) - z).detach()
        dct_rec = z_hat * q_table

        blocks_rec = c_mat.t() @ dct_rec @ c_mat
        ycbcr_rec = blocks_rec.permute(0, 1, 2, 4, 3, 5).contiguous().view(b, 3, h_pad, w_pad) + 128.0

        y_rec = ycbcr_rec[:, 0]
        cb_shift = ycbcr_rec[:, 1] - 128.0
        cr_shift = ycbcr_rec[:, 2] - 128.0

        r_rec = y_rec + 1.402000 * cr_shift
        g_rec = y_rec - 0.344136 * cb_shift - 0.714136 * cr_shift
        b_rec = y_rec + 1.772000 * cb_shift
        rgb_rec = torch.stack([r_rec, g_rec, b_rec], dim=1)

        if pad_h > 0 or pad_w > 0:
            rgb_rec = rgb_rec[:, :, :h, :w]

        u_out = (rgb_rec / 255.0).clamp(0.0, 1.0)
        return (u_out * 2.0 - 1.0).clamp(-1.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        geom = self._center_biased_crop_resize(x)
        return self._differentiable_jpeg(geom)
