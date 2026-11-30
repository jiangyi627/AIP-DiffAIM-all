import json
import math
import os
import torch
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from torchvision.utils import save_image
from tqdm import tqdm
import lpips

from config import get_args
from diffusers import StableDiffusionPipeline, DDIMScheduler
from utils.attack_utils import get_fr_model, compute_weighted_score
from utils.dataset import ImagePairDataset
from utils.inversion_utils import encode_image, encode_text, ddpm_inversion, decode_image, inversion_reverse_one_step
from utils.attentionControl import AttentionStore, register_attention_control
from utils.proxy_channels import T1_Clean, T2_LightPurifyBPDA, T3_HeavyPurifyBPDA, T4_GeomJpegSTE
from utils.saddle_game import (
    FixedShareMWU,
    compute_branch_utility_and_grad,
    one_way_lpips_project,
    pcgrad_aggregate,
    precompute_fr_anchors,
)


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.log_q_path:
        log_dir = os.path.dirname(os.path.abspath(args.log_q_path))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(args.log_q_path, "w", encoding="utf-8"):
            pass

    device = f"cuda:{args.device_id}"

    # Load models
    ldm = StableDiffusionPipeline.from_pretrained(args.ldm_id, local_files_only=True).to(device)
    ldm.scheduler = DDIMScheduler.from_config(args.ldm_id, subfolder="scheduler", local_files_only=True)
    ldm.scheduler.set_timesteps(args.num_diffusion_steps)
    ldm.unet.sample_size = 32 if args.image_size == 256 else 64  # adjust for 256x256 or 512x512 images
    ldm.unet.requires_grad_(False)
    ldm.vae.requires_grad_(False)
    ldm.text_encoder.requires_grad_(False)

    fr_model_dict = {
        'IR152': get_fr_model('IR152', device),
        'IRSE50': get_fr_model('IRSE50', device),
        'FaceNet': get_fr_model('FaceNet', device),
        'MobileFace': get_fr_model('MobileFace', device)
    }
    target_model_name = args.target_model
    surrogate_models = {model_name: model for model_name, model in fr_model_dict.items() if model_name != target_model_name}

    LPIPSloss = lpips.LPIPS(net='alex').to(device)

    # Prepare dataset
    dataset = ImagePairDataset(data_dir=args.dataset, target_size=args.image_size)
    dataset = Subset(dataset, [x for x in range(args.num)])
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    save_path = f'{args.save}/{target_model_name}'
    os.makedirs(save_path, exist_ok=True)

    # Process attack
    print(f"Processing attack model: {target_model_name}")
    for i, (src_img, tgt_img, src_name, tgt_name) in enumerate(dataloader):
        src_img = src_img.to(device)
        tgt_img = tgt_img.to(device)

        print(f"Processing image {i+1}/{len(dataloader)}: {src_name[0]}")

        torch.manual_seed(args.seed + i)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + i)

        if args.mode != "diffaim":
            fr_anchors = precompute_fr_anchors(surrogate_models, src_img, tgt_img)
            mwu = FixedShareMWU(M=4, eta_q=args.eta_q, gamma=args.gamma_fs, device=device)
            global_step_s = 0

        # DDPM inversion
        x0 = encode_image(ldm, src_img)
        xt, zs_all, xts_all = ddpm_inversion(ldm, x0, args.eta, cfg_scale=args.cfg_src, prog_bar=True,
                                             num_inference_steps=args.num_diffusion_steps)
        xT = xts_all[args.num_diffusion_steps - args.skip]
        xTs = xts_all[:(args.num_diffusion_steps - args.skip) + 1]
        zs = zs_all[:(args.num_diffusion_steps - args.skip)]

        timesteps = ldm.scheduler.timesteps.to(device)
        xt = xT.unsqueeze(0) if xT.dim() == 3 else xT
        op = tqdm(timesteps[-zs.shape[0]:])
        t_to_idx = {int(v): k for k, v in enumerate(timesteps[-zs.shape[0]:])}

        # Initialize ensemble weights
        weights_list = [1 / len(surrogate_models)] * len(surrogate_models)
        weights = torch.tensor(weights_list, device=device)

        # Setup attention controller
        if hasattr(ldm.unet, "down_blocks") and len(ldm.unet.down_blocks) > 0:
            ldm.unet.down_blocks[-1]._forward_hooks.clear()
        controller = AttentionStore()
        register_attention_control(ldm, controller)

        text_embedding = None
        uncond_embedding = encode_text(ldm, "")

        if args.mode != "diffaim":
            proxy_branches = [
                T1_Clean(),
                T2_LightPurifyBPDA(ldm, uncond_embedding=uncond_embedding, controller=controller),
                T3_HeavyPurifyBPDA(ldm, uncond_embedding=uncond_embedding, controller=controller),
                T4_GeomJpegSTE(),
            ]

        for _, t in enumerate(op):
            idx = (ldm.scheduler.num_inference_steps - t_to_idx[int(t)] - (ldm.scheduler.num_inference_steps - zs.shape[0] + 1))

            xt_benign = xTs[idx + 1].unsqueeze(0) if xTs[idx + 1].dim() == 3 else xTs[idx + 1]
            xt_benign.requires_grad_(False)

            xt_ori = xt.detach().clone()
            out = inversion_reverse_one_step(ldm, xt_ori, t, zs[idx], uncond_embedding, text_embedding, args.cfg_tar, args.eta,
                                             controller)
            xtm1_ori = out["xtm1"].detach()

            for step_k in range(args.steps):
                controller.reset()
                controller.loss = 0

                xt_adv = xt.detach().clone().requires_grad_(True)
                xt_latents = torch.cat([xt_benign, xt_adv])
                out = inversion_reverse_one_step(ldm, xt_latents, t, zs[idx], uncond_embedding, text_embedding, args.cfg_tar,
                                                 args.eta, controller, requires_grad=True)
                pred_x0 = out["pred_x0"]

                if args.mode == "diffaim":
                    img = ldm.vae.decode(1 / 0.18215 * pred_x0).sample

                    # Identity Convergence
                    id_loss, weights = compute_weighted_score(surrogate_models, img, src_img, tgt_img, weights, diversity=5)

                    # Semantic Divergence
                    middle_feature = controller.middle_feature
                    middle_feature = middle_feature.reshape(middle_feature.shape[0], middle_feature.shape[1], -1)
                    semantic_loss = 1 - F.cosine_similarity(middle_feature[0], middle_feature[1]).mean()

                    # Structural Preservation
                    structural_loss = controller.loss

                    # LPIPS Loss
                    lpips_loss = LPIPSloss(img, src_img)
                    lpips_loss = max(torch.tensor(0), lpips_loss - args.lpips_eps)

                    op.set_postfix(
                        id_score=id_loss.item(),
                        semantic_loss=semantic_loss.item(),
                        structural_loss=structural_loss.item(),
                        lpips_loss=lpips_loss.item(),
                    )

                    loss = 10 + id_loss * args.id_loss_weight \
                        + semantic_loss * args.semantic_loss_weight \
                        - structural_loss * args.structural_loss_weight \
                            - lpips_loss * args.lpips_loss_weight

                    xt_adv.grad = torch.autograd.grad(loss, xt_adv)[0]
                else:
                    global_step_s += 1
                    img = ldm.vae.decode(1 / 0.18215 * pred_x0).sample.clamp(-1.0, 1.0)
                    img_leaf = img.detach().requires_grad_(True)

                    # Semantic Divergence
                    middle_feature = controller.middle_feature
                    middle_feature = middle_feature.reshape(middle_feature.shape[0], middle_feature.shape[1], -1)
                    semantic_loss = 1 - F.cosine_similarity(middle_feature[0], middle_feature[1]).mean()

                    # Structural Preservation
                    structural_loss = controller.loss

                    if args.mode.startswith("pure_t"):
                        branch_idx = int(args.mode[-1]) - 1
                        ell_m, g_m = compute_branch_utility_and_grad(
                            img_leaf,
                            proxy_branches[branch_idx],
                            surrogate_models,
                            fr_anchors,
                            lambda_src=args.lambda_src,
                            tau_tgt=args.tau_tgt,
                            tau_src=args.tau_src,
                        )
                        g_atk = g_m
                        q_list = [1.0 if m == branch_idx else 0.0 for m in range(4)]
                        q_entropy = 0.0
                        ell_vals = [float(ell_m.item()) if m == branch_idx else None for m in range(4)]
                        g_img, lpips_hinge = one_way_lpips_project(
                            g_atk,
                            img_leaf,
                            src_img,
                            LPIPSloss,
                            lpips_eps=args.lpips_eps,
                            id_weight=args.id_loss_weight,
                            lpips_weight=args.lpips_loss_weight,
                            eps=1e-8,
                            enable_projection=True,
                            return_stats=True,
                        )
                        id_score_display = float(ell_m.item())
                    else:
                        ell_tensors = []
                        grads = []
                        for branch_fn in proxy_branches:
                            ell_m, g_m = compute_branch_utility_and_grad(
                                img_leaf,
                                branch_fn,
                                surrogate_models,
                                fr_anchors,
                                lambda_src=args.lambda_src,
                                tau_tgt=args.tau_tgt,
                                tau_src=args.tau_src,
                            )
                            ell_tensors.append(ell_m)
                            grads.append(g_m)

                        ell_vals = [float(v.item()) for v in ell_tensors]

                        if args.mode == "static_all":
                            q_cur = torch.full((4,), 0.25, device=device, dtype=grads[0].dtype)
                            g_atk = sum(q_cur[m] * grads[m] for m in range(4))
                            q_list = [0.25, 0.25, 0.25, 0.25]
                            q_entropy = float(math.log(4.0))
                            g_img, lpips_hinge = one_way_lpips_project(
                                g_atk,
                                img_leaf,
                                src_img,
                                LPIPSloss,
                                lpips_eps=args.lpips_eps,
                                id_weight=args.id_loss_weight,
                                lpips_weight=args.lpips_loss_weight,
                                eps=1e-8,
                                enable_projection=False,
                                return_stats=True,
                            )
                            id_score_display = float(sum(ell_vals) / 4.0)
                        else:
                            q_cur = mwu.update(ell_tensors)
                            perm_seed = args.seed + i * 1000 + global_step_s
                            g_atk = pcgrad_aggregate(grads, q_cur, perm_seed=perm_seed, eps=1e-8)
                            q_list = [float(x) for x in q_cur.detach().cpu().tolist()]
                            q_entropy = mwu.entropy()
                            g_img, lpips_hinge = one_way_lpips_project(
                                g_atk,
                                img_leaf,
                                src_img,
                                LPIPSloss,
                                lpips_eps=args.lpips_eps,
                                id_weight=args.id_loss_weight,
                                lpips_weight=args.lpips_loss_weight,
                                eps=1e-8,
                                enable_projection=True,
                                return_stats=True,
                            )
                            id_score_display = float(sum(q_list[m] * ell_vals[m] for m in range(4)))

                    struct_val = structural_loss.item() if isinstance(structural_loss, torch.Tensor) else float(structural_loss)
                    op.set_postfix(
                        id_score=id_score_display,
                        semantic_loss=semantic_loss.item(),
                        structural_loss=struct_val,
                        lpips_loss=lpips_hinge,
                    )

                    J_latent = (
                        (img * g_img.detach()).sum()
                        + semantic_loss * args.semantic_loss_weight
                        - structural_loss * args.structural_loss_weight
                    )
                    xt_adv.grad = torch.autograd.grad(J_latent, xt_adv)[0]

                    if args.log_q_path:
                        log_record = {
                            "img_idx": i,
                            "src_name": src_name[0],
                            "mode": args.mode,
                            "step_s": global_step_s,
                            "timestep": int(t.item()) if isinstance(t, torch.Tensor) else int(t),
                            "inner_step": step_k,
                            "q": q_list,
                            "entropy": q_entropy,
                            "utilities": ell_vals,
                        }
                        with open(args.log_q_path, "a", encoding="utf-8") as log_f:
                            log_f.write(json.dumps(log_record) + "\n")

                xt_adv = xt_adv + xt_adv.grad * args.step_size
                noise = (xt_adv - xt_ori).clamp(-args.eps, args.eps)
                xt_adv = xt_ori + noise
                xt = xt_adv.detach()

            xt = xtm1_ori + (xt_adv - xt_ori)

        # Generate final adversarial image
        x0_adv = xt.detach().clone()
        x_adv = decode_image(ldm, x0_adv)
        save_image((x_adv + 1) / 2, f"{save_path}/{src_name[0].split('.')[0]}.png")

        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
