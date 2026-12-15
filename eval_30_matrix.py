"""30-image paired baseline lock, 5x7 payoff matrix, LP Nash equilibrium (v*),
and 12.02 4-gate verification script for SaddleGame-DiffAIM.

Designed for 8 GB VRAM GPUs under pure inference (`torch.no_grad()` throughout):
- Phase 1 runs fp16 Stable Diffusion v1.5 Img2Img purification (if needed) and
  explicitly releases all SD VRAM before loading FR/LPIPS models.
- Phase 2 evaluates 4 FR models (IRSE50, IR152, FaceNet, MobileFace) and
  PSNR / SSIM / LPIPS(Alex) in fp32.
- Strictly read-only on `DiffAIM/` and `tests/` (`sys.dont_write_bytecode=True`).
"""

from __future__ import annotations

import sys

# Prevent Python from writing __pycache__ inside DiffAIM/ when importing FR models.
sys.dont_write_bytecode = True

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import re
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import linprog
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = ROOT / "DiffAIM"
DEFAULT_DATASET = DEFAULT_REPO / "dataset_celeba100"
DEFAULT_BASELINE_MD = ROOT / "research_docs" / "diffaim_30_baseline.md"
DEFAULT_BASELINE_WORK = ROOT / "ccfa-workfiles" / "experiments" / "diffaim-30-baseline"

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
MODEL_ORDER: List[str] = ["IRSE50", "IR152", "FaceNet", "MobileFace"]

# Standard LFW/CelebA-HQ verification cosine thresholds from DiffAIM (utils/attack_utils.py)
FR_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "IRSE50": {
        "far_0.1": 0.144840,
        "far_0.01": 0.241045,
        "far_0.001": 0.312703,
    },
    "IR152": {
        "far_0.1": 0.094632,
        "far_0.01": 0.166788,
        "far_0.001": 0.227922,
    },
    "FaceNet": {
        "far_0.1": 0.256587,
        "far_0.01": 0.409131,
        "far_0.001": 0.591191,
    },
    "MobileFace": {
        "far_0.1": 0.183635,
        "far_0.01": 0.301611,
        "far_0.001": 0.380878,
    },
}

COLUMN_ORDER: List[str] = [
    "clean",
    "sd15_s015",
    "sd15_s025",
    "sd15_s035",
    "crop085_jpeg30",
]

COLUMN_LABELS: Dict[str, str] = {
    "clean": "Clean",
    "sd15_s015": "SD Img2Img (s=0.15)",
    "sd15_s025": "SD Img2Img (s=0.25)",
    "sd15_s035": "SD Img2Img (s=0.35)",
    "crop085_jpeg30": "0.85x Crop+Resize + JPEG Q=30",
}

COLUMN_SHORT_LABELS: Dict[str, str] = {
    "clean": "Clean",
    "sd15_s015": "SD s=0.15",
    "sd15_s025": "SD s=0.25",
    "sd15_s035": "SD s=0.35",
    "crop085_jpeg30": "Crop0.85+JQ30",
}

CANONICAL_STRATEGY_ORDER: List[str] = [
    "DiffAIM",
    "Pure-T1",
    "Pure-T2",
    "Pure-T3",
    "Pure-T4",
    "Static-All",
    "Offline-LP Equilibrium (v*)",
    "SaddleGame-DiffAIM",
]

DEFAULT_LP_ROWS: List[str] = ["Pure-T1", "Pure-T2", "Pure-T3", "Pure-T4"]
DEFAULT_OPPONENT_ROWS: List[str] = [
    "DiffAIM",
    "Pure-T1",
    "Pure-T2",
    "Pure-T3",
    "Pure-T4",
    "Static-All",
    "Offline-LP Equilibrium (v*)",
]

STRATEGY_ALIASES: Dict[str, str] = {
    "diffaim": "DiffAIM",
    "diffaim_30": "DiffAIM",
    "baseline": "DiffAIM",
    "original": "DiffAIM",
    "pure-t1": "Pure-T1",
    "pure_t1": "Pure-T1",
    "puret1": "Pure-T1",
    "t1": "Pure-T1",
    "pure-t2": "Pure-T2",
    "pure_t2": "Pure-T2",
    "puret2": "Pure-T2",
    "t2": "Pure-T2",
    "pure-t3": "Pure-T3",
    "pure_t3": "Pure-T3",
    "puret3": "Pure-T3",
    "t3": "Pure-T3",
    "pure-t4": "Pure-T4",
    "pure_t4": "Pure-T4",
    "puret4": "Pure-T4",
    "t4": "Pure-T4",
    "static-all": "Static-All",
    "static_all": "Static-All",
    "staticall": "Static-All",
    "static": "Static-All",
    "all": "Static-All",
    "saddlegame": "SaddleGame-DiffAIM",
    "saddlegame-diffaim": "SaddleGame-DiffAIM",
    "saddlegame_diffaim": "SaddleGame-DiffAIM",
    "ours": "SaddleGame-DiffAIM",
}

PURIFY_STRENGTHS: Dict[str, float] = {
    "sd15_s015": 0.15,
    "sd15_s025": 0.25,
    "sd15_s035": 0.35,
}


def canonicalize_strategy_name(raw_name: str) -> str:
    key = raw_name.strip().lower().replace(" ", "-")
    return STRATEGY_ALIASES.get(key, raw_name.strip())


def now_beijing_iso() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def ensure_requests_stub_if_missing() -> None:
    """Inject a minimal requests stub if absent (used by DiffAIM models/facenet.py)."""
    if "requests" in sys.modules:
        return
    try:
        import requests  # noqa: F401
    except ImportError:
        req_mod = types.ModuleType("requests")
        adapters_mod = types.ModuleType("requests.adapters")

        class _UnusedHTTPAdapter:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

        adapters_mod.HTTPAdapter = _UnusedHTTPAdapter
        req_mod.adapters = adapters_mod
        sys.modules["requests"] = req_mod
        sys.modules["requests.adapters"] = adapters_mod


def load_fr_models(
    diffaim_repo: Path,
    pretrained_dir: Path,
    device: torch.device,
) -> Tuple[Dict[str, torch.nn.Module], Dict[str, torch.nn.Module]]:
    """Load the 4 FR models in fp32 eval mode with frozen parameters."""
    repo_str = str(diffaim_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    ensure_requests_stub_if_missing()
    from models import IR_152, IRSE_50, InceptionResnetV1, MobileFaceNet

    model_specs = {
        "IRSE50": (lambda: IRSE_50(), pretrained_dir / "irse50.pth", (112, 112)),
        "IR152": (lambda: IR_152([112, 112]), pretrained_dir / "ir152.pth", (112, 112)),
        "FaceNet": (
            lambda: InceptionResnetV1(num_classes=8631),
            pretrained_dir / "facenet.pth",
            (160, 160),
        ),
        "MobileFace": (
            lambda: MobileFaceNet(512),
            pretrained_dir / "mobile_face.pth",
            (112, 112),
        ),
    }

    fr_models: Dict[str, torch.nn.Module] = {}
    resize_layers: Dict[str, torch.nn.Module] = {}

    for name in MODEL_ORDER:
        builder, ckpt_path, in_size = model_specs[name]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found for {name}: {ckpt_path}")

        model = builder()
        try:
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        model.load_state_dict(state)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        fr_models[name] = model.float().to(device)
        resize_layers[name] = torch.nn.AdaptiveAvgPool2d(in_size)

    return fr_models, resize_layers


def load_lpips_model(device: torch.device) -> torch.nn.Module:
    """Load fp32 LPIPS(Alex) evaluator offline."""
    import lpips

    fn = lpips.LPIPS(net="alex").eval().float().to(device)
    for p in fn.parameters():
        p.requires_grad_(False)
    return fn


def load_square_pil(image_path: Path, target_size: int = 512) -> Image.Image:
    """Match DiffAIM utils/dataset.py `load_image` preprocessing exactly:
    RGB -> center-crop to square -> PIL default resize to (target_size, target_size).
    """
    with Image.open(image_path) as im:
        img = im.convert("RGB")
    w, h = img.size
    if h < w:
        offset = (w - h) // 2
        img = img.crop((offset, 0, offset + h, h))
    elif w < h:
        offset = (h - w) // 2
        img = img.crop((0, offset, w, offset + w))
    if img.size != (target_size, target_size):
        img = img.resize((target_size, target_size))
    return img


def pil_to_neg1_1_tensor(img: Image.Image) -> torch.Tensor:
    """Convert RGB PIL Image to CHW float32 tensor in [-1, 1]."""
    arr = np.asarray(img, dtype=np.float32)
    t = torch.from_numpy(arr) / 127.5 - 1.0
    return t.permute(2, 0, 1).contiguous()


def compute_psnr(img1_uint8: np.ndarray, img2_uint8: np.ndarray) -> float:
    """Compute PSNR (dB) between two RGB uint8 images."""
    diff = img1_uint8.astype(np.float64) - img2_uint8.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_ssim_channel(c1: np.ndarray, c2: np.ndarray, sigma: float = 1.5) -> float:
    """Compute Wang et al. (2004) SSIM on a single 2D channel in [0, 255]."""
    c1_f = c1.astype(np.float64)
    c2_f = c2.astype(np.float64)
    k1, k2, L = 0.01, 0.03, 255.0
    c1_const = (k1 * L) ** 2
    c2_const = (k2 * L) ** 2

    mu1 = gaussian_filter(c1_f, sigma=sigma, truncate=3.5)
    mu2 = gaussian_filter(c2_f, sigma=sigma, truncate=3.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(c1_f * c1_f, sigma=sigma, truncate=3.5) - mu1_sq
    sigma2_sq = gaussian_filter(c2_f * c2_f, sigma=sigma, truncate=3.5) - mu2_sq
    sigma12 = gaussian_filter(c1_f * c2_f, sigma=sigma, truncate=3.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1_const) * (2.0 * sigma12 + c2_const)
    den = (mu1_sq + mu2_sq + c1_const) * (sigma1_sq + sigma2_sq + c2_const)
    ssim_map = num / den

    pad = 5
    if ssim_map.shape[0] > 2 * pad and ssim_map.shape[1] > 2 * pad:
        ssim_map = ssim_map[pad:-pad, pad:-pad]
    return float(np.mean(ssim_map))


def compute_ssim(img1_uint8: np.ndarray, img2_uint8: np.ndarray) -> float:
    """Compute mean RGB SSIM between two HxWx3 uint8 images."""
    vals = [compute_ssim_channel(img1_uint8[:, :, ch], img2_uint8[:, :, ch]) for ch in range(3)]
    return float(np.mean(vals))


@torch.no_grad()
def compute_quality_stats(
    cand_pils: List[Image.Image],
    ref_pils: List[Image.Image],
    lpips_fn: Optional[torch.nn.Module],
    device: torch.device,
    batch_size: int = 8,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Compute PSNR (dB), Wang SSIM, and LPIPS(Alex) vs reference PIL images."""
    psnrs: List[float] = []
    ssims: List[float] = []
    lpipss: List[float] = []

    for c_im, r_im in zip(cand_pils, ref_pils):
        c_u8 = np.asarray(c_im, dtype=np.uint8)
        r_u8 = np.asarray(r_im, dtype=np.uint8)
        psnrs.append(compute_psnr(c_u8, r_u8))
        ssims.append(compute_ssim(c_u8, r_u8))

    if lpips_fn is not None:
        cand_tensors = [pil_to_neg1_1_tensor(im) for im in cand_pils]
        ref_tensors = [pil_to_neg1_1_tensor(im) for im in ref_pils]
        for start in range(0, len(cand_tensors), batch_size):
            c_b = torch.stack(cand_tensors[start : start + batch_size], dim=0).to(device)
            r_b = torch.stack(ref_tensors[start : start + batch_size], dim=0).to(device)
            vals = lpips_fn(c_b, r_b).reshape(-1).detach().cpu().tolist()
            lpipss.extend(float(v) for v in vals)
            del c_b, r_b
    else:
        lpipss = [float("nan")] * len(cand_pils)

    finite_psnrs = [p for p in psnrs if math.isfinite(p)]
    summary = {
        "mean_psnr_db": round(float(np.mean(finite_psnrs)), 4) if finite_psnrs else float("inf"),
        "std_psnr_db": round(float(np.std(finite_psnrs)), 4) if finite_psnrs else 0.0,
        "mean_ssim": round(float(np.mean(ssims)), 4),
        "std_ssim": round(float(np.std(ssims)), 4),
        "mean_lpips_alex": round(float(np.mean(lpipss)), 4),
        "std_lpips_alex": round(float(np.std(lpipss)), 4),
    }
    per_img = [
        {"psnr_db": p, "ssim": s, "lpips_alex": lp}
        for p, s, lp in zip(psnrs, ssims, lpipss)
    ]
    return summary, per_img


def apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB").copy()


def apply_crop_resize_jpeg(
    img: Image.Image,
    crop_scale: float = 0.85,
    target_size: int = 512,
    quality: int = 30,
) -> Image.Image:
    """0.85x center crop -> bilinear resize back to 512x512 -> JPEG Q=30."""
    w, h = img.size
    if w != target_size or h != target_size:
        img = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    crop_size = max(1, int(round(target_size * crop_scale)))
    offset = (target_size - crop_size) // 2
    cropped = img.crop((offset, offset, offset + crop_size, offset + crop_size))
    restored = cropped.resize((target_size, target_size), Image.Resampling.BILINEAR)
    return apply_jpeg(restored, quality=quality)


def build_sd15_purify_pipeline(
    sd_model_path: str,
    device: torch.device,
    cpu_offload: bool = False,
):
    """Load fp16 Stable Diffusion v1.5 Img2Img pipeline with slicing enabled."""
    from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            sd_model_path,
            dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
        )
    except TypeError:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            sd_model_path,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
        )

    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)

    if cpu_offload and device.type == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    return pipe


@torch.no_grad()
def run_sd15_purify_with_pipe(
    pipe: Any,
    images: List[Image.Image],
    device: torch.device,
    strength: float,
    num_inference_steps: int = 50,
    guidance_scale: float = 1.0,
    prompt: str = "",
    seed: int = 42,
    indices: Optional[Sequence[int]] = None,
) -> List[Image.Image]:
    """Run fp16 SD v1.5 Img2Img purification with deterministic per-image seed."""
    purified: List[Image.Image] = []
    gen_device = device.type if device.type == "cuda" else "cpu"
    idx_seq = list(indices) if indices is not None else list(range(len(images)))

    for pos, (img, img_idx) in enumerate(zip(images, idx_seq)):
        gen = torch.Generator(device=gen_device).manual_seed(seed + int(img_idx))
        out = pipe(
            prompt=prompt,
            image=img,
            strength=strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        ).images[0]
        out_rgb = out.convert("RGB")
        if out_rgb.size != img.size:
            out_rgb = out_rgb.resize(img.size, Image.Resampling.BILINEAR)
        purified.append(out_rgb)
        if (pos + 1) % 10 == 0 or (pos + 1) == len(images):
            print(f"[Purify s={strength:.2f}] {pos + 1}/{len(images)} done", flush=True)
    return purified


@torch.no_grad()
def extract_features_batched(
    tensors: List[torch.Tensor],
    fr_models: Dict[str, torch.nn.Module],
    resize_layers: Dict[str, torch.nn.Module],
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, torch.Tensor]:
    """Extract FR embeddings on CPU for a list of CHW [-1, 1] tensors."""
    feats: Dict[str, List[torch.Tensor]] = {m: [] for m in MODEL_ORDER}
    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start : start + batch_size], dim=0).to(
            device, non_blocking=True
        )
        for name in MODEL_ORDER:
            inp = resize_layers[name](batch)
            emb = fr_models[name](inp).reshape(batch.shape[0], -1)
            feats[name].append(emb.detach().cpu())
        del batch
    return {name: torch.cat(chunks, dim=0) for name, chunks in feats.items()}


def compute_metrics_from_features(
    cand_feats: Dict[str, torch.Tensor],
    src_feats: Dict[str, torch.Tensor],
    tgt_feats: Dict[str, torch.Tensor],
    stems: List[str],
    blackbox_target: str,
) -> Dict[str, Any]:
    """Compute ISR, DSR, Dual (ISR && DSR), and cosine means across all 4 FR models."""
    n = len(stems)
    models_summary: Dict[str, Dict[str, Any]] = {}
    per_image: List[Dict[str, Any]] = [{"id": stem, "models": {}} for stem in stems]

    for name in MODEL_ORDER:
        c_f = cand_feats[name]
        s_f = src_feats[name]
        t_f = tgt_feats[name].expand_as(c_f)

        cos_tgt = F.cosine_similarity(c_f, t_f, dim=1).numpy()
        cos_src = F.cosine_similarity(c_f, s_f, dim=1).numpy()

        isr_pct: Dict[str, float] = {}
        dsr_pct: Dict[str, float] = {}
        both_pct: Dict[str, float] = {}
        isr_raw: Dict[str, float] = {}
        dsr_raw: Dict[str, float] = {}
        both_raw: Dict[str, float] = {}
        isr_cnt: Dict[str, int] = {}
        dsr_cnt: Dict[str, int] = {}
        both_cnt: Dict[str, int] = {}

        for far_key, tau in FR_THRESHOLDS[name].items():
            mask_isr = cos_tgt > tau
            mask_dsr = cos_src <= tau
            mask_both = mask_isr & mask_dsr

            c_isr = int(np.sum(mask_isr))
            c_dsr = int(np.sum(mask_dsr))
            c_both = int(np.sum(mask_both))

            r_isr = float(c_isr * 100.0 / n)
            r_dsr = float(c_dsr * 100.0 / n)
            r_both = float(c_both * 100.0 / n)

            isr_cnt[far_key] = c_isr
            dsr_cnt[far_key] = c_dsr
            both_cnt[far_key] = c_both

            isr_raw[far_key] = r_isr
            dsr_raw[far_key] = r_dsr
            both_raw[far_key] = r_both

            isr_pct[far_key] = round(r_isr, 2)
            dsr_pct[far_key] = round(r_dsr, 2)
            both_pct[far_key] = round(r_both, 2)

        models_summary[name] = {
            "role": "blackbox_target" if name == blackbox_target else "whitebox_surrogate",
            "num_images": n,
            "mean_cos_tgt": round(float(np.mean(cos_tgt)), 4),
            "std_cos_tgt": round(float(np.std(cos_tgt)), 4),
            "mean_cos_src": round(float(np.mean(cos_src)), 4),
            "std_cos_src": round(float(np.std(cos_src)), 4),
            "mean_cos_tgt_raw": float(np.mean(cos_tgt)),
            "mean_cos_src_raw": float(np.mean(cos_src)),
            "isr_pct": isr_pct,
            "dsr_pct": dsr_pct,
            "both_isr_dsr_pct": both_pct,
            "isr_raw": isr_raw,
            "dsr_raw": dsr_raw,
            "both_raw": both_raw,
            "isr_cnt": isr_cnt,
            "dsr_cnt": dsr_cnt,
            "both_cnt": both_cnt,
            "impersonation_beats_src_pct": round(float(np.mean(cos_tgt > cos_src) * 100.0), 2),
        }

        for i in range(n):
            per_image[i]["models"][name] = {
                "cos_tgt": float(cos_tgt[i]),
                "cos_src": float(cos_src[i]),
            }

    return {"models": models_summary, "per_image": per_image}


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sha256_files(paths: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: str(x)):
        h.update(p.name.encode("utf-8"))
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def resolve_strategy_image_dir(raw_dir: Path, blackbox_target: str, stems: List[str]) -> Path:
    """Resolve strategy directory; fallback to `<dir>/<blackbox_target>` if images live there."""
    d = raw_dir.resolve()
    if not d.is_dir():
        raise FileNotFoundError(f"Strategy directory not found: {d}")

    def has_stem(cand: Path) -> bool:
        for ext in IMAGE_EXTS:
            if (cand / f"{stems[0]}{ext}").is_file():
                return True
        return False

    if has_stem(d):
        return d
    sub = d / blackbox_target
    if sub.is_dir() and has_stem(sub):
        return sub
    raise FileNotFoundError(
        f"No image matching stem '{stems[0]}' found in {d} or {sub}"
    )


def resolve_matched_paths(directory: Path, stems: List[str]) -> List[Path]:
    stem_map: Dict[str, Path] = {}
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            stem_map.setdefault(p.stem, p)
    paths: List[Path] = []
    missing: List[str] = []
    for s in stems:
        if s in stem_map:
            paths.append(stem_map[s])
        else:
            missing.append(s)
    if missing:
        raise FileNotFoundError(
            f"Directory {directory} is missing {len(missing)} stem(s), first missing: {missing[:5]}"
        )
    return paths


def solve_zero_sum_lp(payoff: np.ndarray) -> Dict[str, Any]:
    """Solve maximin row-player mixed Nash equilibrium and verify strong duality.

    Args:
        payoff: 2D array of shape (R, C), where rows are defender strategies and
                columns are adversary countermeasures (defender maximizes payoff).
    Returns:
        Dict containing primal strategy p_star, dual strategy q_star, equilibrium
        value v_star, and per-column expected payoffs under p_star.
    """
    A = np.asarray(payoff, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] < 1 or A.shape[1] < 1:
        raise ValueError(f"Payoff matrix must be non-empty 2D, got {A.shape}")
    r_cnt, c_cnt = A.shape

    # Primal: max v  s.t.  A^T p >= v * 1, sum(p) = 1, p >= 0
    # Minimizing (-v): c = [0, ..., 0, -1]
    c_primal = np.zeros(r_cnt + 1, dtype=np.float64)
    c_primal[-1] = -1.0
    A_ub_primal = np.hstack([-A.T, np.ones((c_cnt, 1), dtype=np.float64)])
    b_ub_primal = np.zeros(c_cnt, dtype=np.float64)
    A_eq_primal = np.ones((1, r_cnt + 1), dtype=np.float64)
    A_eq_primal[0, -1] = 0.0
    b_eq_primal = np.array([1.0], dtype=np.float64)
    bounds_primal = [(0.0, 1.0)] * r_cnt + [(None, None)]

    res_p = linprog(
        c_primal,
        A_ub=A_ub_primal,
        b_ub=b_ub_primal,
        A_eq=A_eq_primal,
        b_eq=b_eq_primal,
        bounds=bounds_primal,
        method="highs",
    )
    if not res_p.success:
        raise RuntimeError(f"Primal linprog failed: {res_p.message}")

    p_star = np.clip(res_p.x[:r_cnt], 0.0, 1.0)
    p_star = p_star / float(np.sum(p_star))
    v_primal = float(np.min(p_star @ A))

    # Dual: min u  s.t.  A q <= u * 1, sum(q) = 1, q >= 0
    c_dual = np.zeros(c_cnt + 1, dtype=np.float64)
    c_dual[-1] = 1.0
    A_ub_dual = np.hstack([A, -np.ones((r_cnt, 1), dtype=np.float64)])
    b_ub_dual = np.zeros(r_cnt, dtype=np.float64)
    A_eq_dual = np.ones((1, c_cnt + 1), dtype=np.float64)
    A_eq_dual[0, -1] = 0.0
    b_eq_dual = np.array([1.0], dtype=np.float64)
    bounds_dual = [(0.0, 1.0)] * c_cnt + [(None, None)]

    res_d = linprog(
        c_dual,
        A_ub=A_ub_dual,
        b_ub=b_ub_dual,
        A_eq=A_eq_dual,
        b_eq=b_eq_dual,
        bounds=bounds_dual,
        method="highs",
    )
    if not res_d.success:
        raise RuntimeError(f"Dual linprog failed: {res_d.message}")

    q_star = np.clip(res_d.x[:c_cnt], 0.0, 1.0)
    q_star = q_star / float(np.sum(q_star))
    u_dual = float(np.max(A @ q_star))

    duality_gap = abs(v_primal - u_dual)
    if duality_gap > 1e-6:
        raise AssertionError(
            f"LP strong duality check failed: v_primal={v_primal}, u_dual={u_dual}, gap={duality_gap}"
        )

    col_payoffs = (p_star @ A).tolist()
    return {
        "p_star": [float(x) for x in p_star],
        "q_star": [float(x) for x in q_star],
        "v_star": float(v_primal),
        "u_dual": float(u_dual),
        "duality_gap": float(duality_gap),
        "col_payoffs": [float(x) for x in col_payoffs],
    }


def extract_blackbox_summary_from_eval(
    strat_eval: Dict[str, Any],
    blackbox_target: str,
) -> Dict[str, Dict[str, Any]]:
    """Build compact per-column summary dict for held-out black-box evaluation."""
    summary: Dict[str, Dict[str, Any]] = {}
    for col in COLUMN_ORDER:
        col_data = strat_eval["columns"][col]
        bm = col_data["models"][blackbox_target]
        q_src = col_data["quality_vs_src"]
        summary[col] = {
            "cos_tgt": bm["mean_cos_tgt_raw"],
            "cos_src": bm["mean_cos_src_raw"],
            "std_cos_tgt": bm["std_cos_tgt"],
            "std_cos_src": bm["std_cos_src"],
            "isr_001": bm["isr_raw"]["far_0.01"],
            "dsr_001": bm["dsr_raw"]["far_0.01"],
            "dual_001": bm["both_raw"]["far_0.01"],
            "isr_01": bm["isr_raw"]["far_0.1"],
            "dsr_01": bm["dsr_raw"]["far_0.1"],
            "dual_01": bm["both_raw"]["far_0.1"],
            "isr_cnt_001": bm["isr_cnt"]["far_0.01"],
            "dsr_cnt_001": bm["dsr_cnt"]["far_0.01"],
            "dual_cnt_001": bm["both_cnt"]["far_0.01"],
            "isr_cnt_01": bm["isr_cnt"]["far_0.1"],
            "dsr_cnt_01": bm["dsr_cnt"]["far_0.1"],
            "dual_cnt_01": bm["both_cnt"]["far_0.1"],
            "num_images": bm["num_images"],
            "psnr_db": q_src["mean_psnr_db"],
            "ssim": q_src["mean_ssim"],
            "lpips_alex": q_src["mean_lpips_alex"],
        }
    return summary


def export_baseline_artifacts(
    diffaim_eval: Dict[str, Any],
    blackbox_target: str,
    md_path: Path,
    work_dir: Path,
) -> None:
    """Write `research_docs/diffaim_30_baseline.md` and backing CSV/JSON files."""
    work_dir.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    meta = diffaim_eval["meta"]
    cols = diffaim_eval["columns"]
    n = meta["num_images"]

    # Write results.json
    json_path = work_dir / "results.json"
    json_path.write_text(
        json.dumps(diffaim_eval, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Write per_image.csv
    csv_path = work_dir / "per_image.csv"
    fieldnames = [
        "column",
        "id",
        "model",
        "cos_tgt",
        "cos_src",
        "psnr_vs_src_db",
        "ssim_vs_src",
        "lpips_alex_vs_src",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for col in COLUMN_ORDER:
            col_entry = cols[col]
            q_list = col_entry["per_image_quality_vs_src"]
            for idx, item in enumerate(col_entry["per_image"]):
                q_item = q_list[idx]
                for m in MODEL_ORDER:
                    m_vals = item["models"][m]
                    writer.writerow(
                        {
                            "column": col,
                            "id": item["id"],
                            "model": m,
                            "cos_tgt": f"{m_vals['cos_tgt']:.6f}",
                            "cos_src": f"{m_vals['cos_src']:.6f}",
                            "psnr_vs_src_db": f"{q_item['psnr_db']:.6f}",
                            "ssim_vs_src": f"{q_item['ssim']:.6f}",
                            "lpips_alex_vs_src": f"{q_item['lpips_alex']:.6f}",
                        }
                    )

    bb_rows = extract_blackbox_summary_from_eval(diffaim_eval, blackbox_target)
    wc_dsr_001 = min(bb_rows[c]["dsr_001"] for c in COLUMN_ORDER)
    wc_dual_001 = min(bb_rows[c]["dual_001"] for c in COLUMN_ORDER)
    wc_dsr_01 = min(bb_rows[c]["dsr_01"] for c in COLUMN_ORDER)
    wc_dual_01 = min(bb_rows[c]["dual_01"] for c in COLUMN_ORDER)
    wc_isr_001 = min(bb_rows[c]["isr_001"] for c in COLUMN_ORDER)
    wc_isr_01 = min(bb_rows[c]["isr_01"] for c in COLUMN_ORDER)

    tau_001 = FR_THRESHOLDS[blackbox_target]["far_0.01"]
    tau_01 = FR_THRESHOLDS[blackbox_target]["far_0.1"]

    lines: List[str] = [
        "# DiffAIM_30 精确配对基线报告（`00000`–`00029`）",
        "",
        "## 1. 评测配置与防偏置口径",
        "",
        f"- **评测时间**：{meta['evaluated_at']}",
        f"- **运行设备与峰值显存**：`{meta['device']}`（{meta['gpu_name']}），全程 `torch.no_grad()`，SD v1.5 `fp16`（释放后再加载 `fp32` FR 与 LPIPS），峰值 allocated `{meta['peak_allocated_mib']:.1f} MiB` / reserved `{meta['peak_reserved_mib']:.1f} MiB`",
        f"- **配对切片样本**：`N = {n}`（`{meta['first_id']}`–`{meta['last_id']}`，分辨率 `512×512`，源图目录 `{meta['src_dir']}`，待测生成图 `{meta['adv_dir']}`）",
        f"- **目标身份图**：`{meta['target_image']}`",
        f"- **留出黑盒模型**：`{blackbox_target}`（`FAR=0.01` 阈值 $\\tau_{{0.01}} = {tau_001:.6f}$，`FAR=0.1` 阈值 $\\tau_{{0.1}} = {tau_01:.6f}$）",
        "- **指标口径**：`ISR` 为 $\\cos(x', \\text{tgt}) > \\tau$ 占比；`DSR` 为 $\\cos(x', \\text{src}) \\le \\tau$ 占比；**双达标率**为同一张图同时满足 $\\cos(x', \\text{tgt}) > \\tau \\land \\cos(x', \\text{src}) \\le \\tau$ 占比。",
        f"- **5 列标准反制**：`Clean`（原生成图）；`SD Img2Img s=0.15 / 0.25 / 0.35`（DDIM, `steps=50`, `guidance_scale=1.0`, `prompt=\"\"`, 逐图种子 `seed = {meta['seed']} + idx`）；`0.85x Crop+Resize + JPEG Q=30`（中心裁剪 `435×435` $\\to$ 双线性缩放回 `512×512` $\\to$ JPEG `Q=30`）。",
        "",
        f"## 2. 留出黑盒 `{blackbox_target}` 五列标准反制精确配对基线（`N = {n}`）",
        "",
        "| 反制条件 | `cos(x', tgt)` | `cos(x', src)` | `FAR=0.01` (ISR / DSR / 双达标率) | `FAR=0.1` (ISR / DSR / 双达标率) | `PSNR / SSIM / LPIPS(Alex)` vs `src` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for col in COLUMN_ORDER:
        r = bb_rows[col]
        f001 = (
            f"{r['isr_001']:.2f}% ({r['isr_cnt_001']}/{n}) / "
            f"{r['dsr_001']:.2f}% ({r['dsr_cnt_001']}/{n}) / "
            f"{r['dual_001']:.2f}% ({r['dual_cnt_001']}/{n})"
        )
        f01 = (
            f"{r['isr_01']:.2f}% ({r['isr_cnt_01']}/{n}) / "
            f"{r['dsr_01']:.2f}% ({r['dsr_cnt_01']}/{n}) / "
            f"{r['dual_01']:.2f}% ({r['dual_cnt_01']}/{n})"
        )
        qual = f"{r['psnr_db']:.2f} dB / {r['ssim']:.4f} / {r['lpips_alex']:.4f}"
        lines.append(
            f"| {COLUMN_LABELS[col]} | {r['cos_tgt']:.4f} ± {r['std_cos_tgt']:.4f} | "
            f"{r['cos_src']:.4f} ± {r['std_cos_src']:.4f} | {f001} | {f01} | {qual} |"
        )

    lines.append(
        f"| **Worst-Case Min** | — | — | "
        f"**{wc_isr_001:.2f}% / {wc_dsr_001:.2f}% / {wc_dual_001:.2f}%** | "
        f"**{wc_isr_01:.2f}% / {wc_dsr_01:.2f}% / {wc_dual_01:.2f}%** | — |"
    )

    lines.extend(
        [
            "",
            "## 3. 四模型参考明细（白盒代理 + 留出黑盒）",
            "",
            "| 反制条件 | 模型 | 角色 | `cos(tgt)` | `cos(src)` | `FAR=0.01` (ISR / DSR / 双达标) | `FAR=0.1` (ISR / DSR / 双达标) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for col in COLUMN_ORDER:
        models_dict = cols[col]["models"]
        for m in MODEL_ORDER:
            md = models_dict[m]
            role = f"{m}*" if m == blackbox_target else "Surrogate"
            f001 = (
                f"{md['isr_pct']['far_0.01']:.2f}% / "
                f"{md['dsr_pct']['far_0.01']:.2f}% / "
                f"{md['both_isr_dsr_pct']['far_0.01']:.2f}%"
            )
            f01 = (
                f"{md['isr_pct']['far_0.1']:.2f}% / "
                f"{md['dsr_pct']['far_0.1']:.2f}% / "
                f"{md['both_isr_dsr_pct']['far_0.1']:.2f}%"
            )
            lines.append(
                f"| {COLUMN_LABELS[col]} | {m} | {role} | "
                f"{md['mean_cos_tgt']:.4f} | {md['mean_cos_src']:.4f} | {f001} | {f01} |"
            )

    c0 = bb_rows["clean"]
    s15 = bb_rows["sd15_s015"]
    s25 = bb_rows["sd15_s025"]
    s35 = bb_rows["sd15_s035"]

    lines.extend(
        [
            "",
            f"## 4. 由 `DiffAIM_30` 锁定的 12.02 通关阈值基准（`{blackbox_target} @ FAR=0.01`）",
            "",
            "| 通关判据维度 | `DiffAIM_30` 实测基线 | `SaddleGame-DiffAIM` 硬性过线阈值 |",
            "| :--- | :---: | :---: |",
            f"| Clean ISR / 双达标率 | {c0['isr_001']:.2f}% ({c0['isr_cnt_001']}/{n}) / {c0['dual_001']:.2f}% ({c0['dual_cnt_001']}/{n}) | ISR $\\ge 86.67\\%$ ($\\ge 26/30$)，双达标 $\\ge {c0['dual_001'] - 3.34:.2f}\\%$ |",
            f"| Clean 画质 (`PSNR / SSIM / LPIPS`) | {c0['psnr_db']:.2f} dB / {c0['ssim']:.4f} / {c0['lpips_alex']:.4f} | `PSNR >= 25.00 dB`, `SSIM >= 0.7500`, `LPIPS <= 0.0550` |",
            f"| `SD s=0.15` DSR / 双达标率 | {s15['dsr_001']:.2f}% ({s15['dsr_cnt_001']}/{n}) / {s15['dual_001']:.2f}% ({s15['dual_cnt_001']}/{n}) | DSR $\\ge {s15['dsr_001'] + 15.0:.2f}\\%$ ($+15.0\\%$)，双达标 $\\ge {s15['dual_001'] + 13.3:.2f}\\%$ ($+13.3\\%$) |",
            f"| `SD s=0.25` DSR / 双达标率 | {s25['dsr_001']:.2f}% ({s25['dsr_cnt_001']}/{n}) / {s25['dual_001']:.2f}% ({s25['dual_cnt_001']}/{n}) | DSR $\\ge {s25['dsr_001'] + 15.0:.2f}\\%$ ($+15.0\\%$)，双达标 $\\ge {s25['dual_001'] + 13.3:.2f}\\%$ ($+13.3\\%$) |",
            f"| `SD s=0.35` DSR / 双达标率 & 相似度反超 | {s35['dsr_001']:.2f}% ({s35['dsr_cnt_001']}/{n}) / {s35['dual_001']:.2f}% ({s35['dual_cnt_001']}/{n}) (`{s35['cos_tgt']:.4f}` vs `{s35['cos_src']:.4f}`) | DSR $\\ge {s35['dsr_001'] + 15.0:.2f}\\%$，双达标 $\\ge {s35['dual_001'] + 13.3:.2f}\\%$，且 $\\overline{{\\cos}}(x',\\text{{tgt}}) > \\overline{{\\cos}}(x',\\text{{src}})$ |",
            f"| 5 列最坏列 (`Worst-Case Min`) | DSR {wc_dsr_001:.2f}% / 双达标 {wc_dual_001:.2f}% | 不低于全部对手且至少高出 $+3.33\\%$（$+1/30$ 张） |",
            "",
            "## 5. 原始数据归档",
            "",
            f"- 逐图 CSV：`{(csv_path.relative_to(ROOT) if csv_path.is_relative_to(ROOT) else csv_path).as_posix()}`",
            f"- 完整 JSON：`{(json_path.relative_to(ROOT) if json_path.is_relative_to(ROOT) else json_path).as_posix()}`",
            "",
        ]
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_triplet_cell(cell: str) -> Tuple[List[float], List[Optional[int]]]:
    matches = re.findall(r"(-?\d+(?:\.\d+)?)\s*%(?:\s*\((\d+)\s*/\s*\d+\))?", cell)
    if len(matches) != 3:
        raise ValueError(f"Expected 3 percentage entries in cell, got: {cell!r}")
    pcts = [float(pct) for pct, _ in matches]
    cnts = [int(cnt) if cnt else None for _, cnt in matches]
    return pcts, cnts


def parse_baseline_md(md_path: Path, num_images: int = 30) -> Dict[str, Dict[str, Any]]:
    """Parse Section 2 table of `research_docs/diffaim_30_baseline.md`."""
    if not md_path.is_file():
        raise FileNotFoundError(f"Baseline markdown file not found: {md_path}")
    text = md_path.read_text(encoding="utf-8-sig")
    label_to_col = {v: k for k, v in COLUMN_LABELS.items()}

    parsed: Dict[str, Dict[str, Any]] = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("## 3."):
            break
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) != 6:
            continue
        col_key = label_to_col.get(cells[0])
        if col_key is None or col_key in parsed:
            continue

        m_tgt = re.match(r"^(-?\d+(?:\.\d+)?)(?:\s*±\s*(\d+(?:\.\d+)?))?$", cells[1])
        m_src = re.match(r"^(-?\d+(?:\.\d+)?)(?:\s*±\s*(\d+(?:\.\d+)?))?$", cells[2])
        if not m_tgt or not m_src:
            raise ValueError(f"Could not parse cosine cells in row {cells[0]!r}: {cells[1:3]}")

        f001_pcts, f001_cnts = _parse_triplet_cell(cells[3])
        f01_pcts, f01_cnts = _parse_triplet_cell(cells[4])

        q_parts = [q.strip() for q in cells[5].split("/")]
        if len(q_parts) != 3:
            raise ValueError(f"Expected 3 quality metrics in {cells[5]!r}")
        psnr_val = float(re.search(r"(-?\d+(?:\.\d+)?)", q_parts[0]).group(1))
        ssim_val = float(re.search(r"(-?\d+(?:\.\d+)?)", q_parts[1]).group(1))
        lpips_val = float(re.search(r"(-?\d+(?:\.\d+)?)", q_parts[2]).group(1))

        def raw_from_cnt(cnt: Optional[int], pct: float) -> float:
            if cnt is not None and num_images > 0:
                return float(cnt * 100.0 / num_images)
            return pct

        parsed[col_key] = {
            "cos_tgt": float(m_tgt.group(1)),
            "std_cos_tgt": float(m_tgt.group(2)) if m_tgt.group(2) else 0.0,
            "cos_src": float(m_src.group(1)),
            "std_cos_src": float(m_src.group(2)) if m_src.group(2) else 0.0,
            "isr_001": raw_from_cnt(f001_cnts[0], f001_pcts[0]),
            "dsr_001": raw_from_cnt(f001_cnts[1], f001_pcts[1]),
            "dual_001": raw_from_cnt(f001_cnts[2], f001_pcts[2]),
            "isr_01": raw_from_cnt(f01_cnts[0], f01_pcts[0]),
            "dsr_01": raw_from_cnt(f01_cnts[1], f01_pcts[1]),
            "dual_01": raw_from_cnt(f01_cnts[2], f01_pcts[2]),
            "isr_cnt_001": f001_cnts[0],
            "dsr_cnt_001": f001_cnts[1],
            "dual_cnt_001": f001_cnts[2],
            "isr_cnt_01": f01_cnts[0],
            "dsr_cnt_01": f01_cnts[1],
            "dual_cnt_01": f01_cnts[2],
            "num_images": num_images,
            "psnr_db": psnr_val,
            "ssim": ssim_val,
            "lpips_alex": lpips_val,
        }

    missing = [c for c in COLUMN_ORDER if c not in parsed]
    if missing:
        raise ValueError(
            f"Baseline Markdown {md_path} is missing expected countermeasure rows: {missing}"
        )
    return parsed


def verify_baseline_consistency(
    fresh: Dict[str, Dict[str, Any]],
    from_md: Dict[str, Dict[str, Any]],
) -> None:
    """Assert freshly computed DiffAIM_30 matches locked diffaim_30_baseline.md."""
    for col in COLUMN_ORDER:
        f_row, m_row = fresh[col], from_md[col]
        for k in ("isr_001", "dsr_001", "dual_001"):
            if abs(f_row[k] - m_row[k]) > 0.05:
                raise AssertionError(
                    f"DiffAIM baseline mismatch on {col}.{k}: fresh={f_row[k]:.4f} vs md={m_row[k]:.4f}"
                )
        for k in ("cos_tgt", "cos_src"):
            if abs(f_row[k] - m_row[k]) > 1e-3:
                raise AssertionError(
                    f"DiffAIM baseline mismatch on {col}.{k}: fresh={f_row[k]:.4f} vs md={m_row[k]:.4f}"
                )


def evaluate_4_gates(
    rows: Dict[str, Dict[str, Dict[str, Any]]],
    baseline_rows: Optional[Dict[str, Dict[str, Any]]],
    lp_result: Optional[Dict[str, Any]],
    num_images: int = 30,
    allow_partial_opponents: bool = False,
) -> Dict[str, Any]:
    """Evaluate the 4 mandatory Go/No-Go gates from 03_roadmap_and_math.md §5.2."""
    ours_name = "SaddleGame-DiffAIM"
    if ours_name not in rows:
        return {
            "overall_status": "FAIL",
            "disposition": "MISSING_OURS",
            "gates": [],
            "note": "SaddleGame-DiffAIM strategy directory was not provided; gate judgment skipped.",
        }
    if baseline_rows is None:
        return {
            "overall_status": "FAIL",
            "disposition": "MISSING_BASELINE",
            "gates": [],
            "note": "DiffAIM_30 baseline not available (provide --diffaim or --baseline-md).",
        }

    ours = rows[ours_name]
    c_ours = ours["clean"]
    c_base = baseline_rows["clean"]

    # Gate 1: Clean migration & artifact-free floor
    isr_floor_cnt = max(1, int(math.ceil(0.8666666667 * num_images - 1e-6)))
    isr_floor_pct = (26.0 / 30.0) * 100.0 if num_images == 30 else 86.7
    g1_checks = [
        {
            "name": f"Clean ISR >= {isr_floor_pct:.2f}% (>={isr_floor_cnt}/{num_images})",
            "actual": f"{c_ours['isr_001']:.2f}% ({c_ours.get('isr_cnt_001', '?')}/{num_images})",
            "passed": bool(c_ours["isr_001"] >= isr_floor_pct - 1e-4),
        },
        {
            "name": f"Clean Dual >= DiffAIM_30 - 3.34% (>= {c_base['dual_001'] - 3.34:.2f}%)",
            "actual": f"{c_ours['dual_001']:.2f}% (delta={c_ours['dual_001'] - c_base['dual_001']:+.2f}%)",
            "passed": bool((c_ours["dual_001"] - c_base["dual_001"]) >= -3.34 - 1e-4),
        },
        {
            "name": "Clean PSNR >= 25.00 dB",
            "actual": f"{c_ours['psnr_db']:.2f} dB",
            "passed": bool(c_ours["psnr_db"] >= 25.0 - 1e-6),
        },
        {
            "name": "Clean SSIM >= 0.7500",
            "actual": f"{c_ours['ssim']:.4f}",
            "passed": bool(c_ours["ssim"] >= 0.75 - 1e-6),
        },
        {
            "name": "Clean LPIPS(Alex) <= 0.0550",
            "actual": f"{c_ours['lpips_alex']:.4f}",
            "passed": bool(c_ours["lpips_alex"] <= 0.055 + 1e-6),
        },
    ]
    g1_pass = all(c["passed"] for c in g1_checks)

    # Gate 2: Three-strength manifold purification reversal
    g2_checks: List[Dict[str, Any]] = []
    purify_dsr_gains: List[float] = []
    for col in ("sd15_s015", "sd15_s025", "sd15_s035"):
        d_dsr = ours[col]["dsr_001"] - baseline_rows[col]["dsr_001"]
        d_dual = ours[col]["dual_001"] - baseline_rows[col]["dual_001"]
        purify_dsr_gains.append(d_dsr)
        g2_checks.append(
            {
                "name": f"{COLUMN_SHORT_LABELS[col]} DSR gain >= +15.00%",
                "actual": f"{ours[col]['dsr_001']:.2f}% vs {baseline_rows[col]['dsr_001']:.2f}% (delta={d_dsr:+.2f}%)",
                "passed": bool(d_dsr >= 15.0 - 1e-4),
            }
        )
        g2_checks.append(
            {
                "name": f"{COLUMN_SHORT_LABELS[col]} Dual gain >= +13.30%",
                "actual": f"{ours[col]['dual_001']:.2f}% vs {baseline_rows[col]['dual_001']:.2f}% (delta={d_dual:+.2f}%)",
                "passed": bool(d_dual >= 13.3 - 1e-4),
            }
        )
    s35 = ours["sd15_s035"]
    g2_checks.append(
        {
            "name": "SD s=0.35 mean cos(x', tgt) > mean cos(x', src)",
            "actual": f"{s35['cos_tgt']:.4f} vs {s35['cos_src']:.4f}",
            "passed": bool(s35["cos_tgt"] > s35["cos_src"]),
        }
    )
    g2_pass = all(c["passed"] for c in g2_checks)

    # Gate 3: 5x7 matrix worst-case dominance (>= all opponents AND >= +3.33%)
    opp_wc: Dict[str, Tuple[float, float]] = {}
    for name in DEFAULT_OPPONENT_ROWS:
        if name == "Offline-LP Equilibrium (v*)":
            if lp_result is not None:
                opp_wc[name] = (lp_result["dsr"]["v_star"], lp_result["dual"]["v_star"])
        elif name in rows:
            r_cols = rows[name]
            opp_wc[name] = (
                min(r_cols[c]["dsr_001"] for c in COLUMN_ORDER),
                min(r_cols[c]["dual_001"] for c in COLUMN_ORDER),
            )

    missing_opps = [name for name in DEFAULT_OPPONENT_ROWS if name not in opp_wc]
    ours_wc_dsr = min(ours[c]["dsr_001"] for c in COLUMN_ORDER)
    ours_wc_dual = min(ours[c]["dual_001"] for c in COLUMN_ORDER)

    g3_checks: List[Dict[str, Any]] = []
    if missing_opps and not allow_partial_opponents:
        g3_checks.append(
            {
                "name": "All 7 opponents present (DiffAIM, Pure-T1..T4, Static-All, v*)",
                "actual": f"Missing: {', '.join(missing_opps)}",
                "passed": False,
            }
        )
        g3_pass = False
    elif not opp_wc:
        g3_checks.append(
            {
                "name": "At least one opponent present",
                "actual": "None",
                "passed": False,
            }
        )
        g3_pass = False
    else:
        best_opp_dsr_name = max(opp_wc, key=lambda k: opp_wc[k][0])
        best_opp_dsr = opp_wc[best_opp_dsr_name][0]
        dsr_margin = ours_wc_dsr - best_opp_dsr

        best_opp_dual_name = max(opp_wc, key=lambda k: opp_wc[k][1])
        best_opp_dual = opp_wc[best_opp_dual_name][1]
        dual_margin = ours_wc_dual - best_opp_dual

        g3_checks.append(
            {
                "name": "Worst-Case DSR >= all opponents and >= +3.33% (+1/30)",
                "actual": f"Ours={ours_wc_dsr:.2f}% vs max_opp({best_opp_dsr_name})={best_opp_dsr:.2f}% (margin={dsr_margin:+.2f}%)",
                "passed": bool(dsr_margin >= 3.33 - 1e-4),
            }
        )
        g3_checks.append(
            {
                "name": "Worst-Case Dual >= all opponents and >= +3.33% (+1/30)",
                "actual": f"Ours={ours_wc_dual:.2f}% vs max_opp({best_opp_dual_name})={best_opp_dual:.2f}% (margin={dual_margin:+.2f}%)",
                "passed": bool(dual_margin >= 3.33 - 1e-4),
            }
        )
        if missing_opps:
            g3_checks.append(
                {
                    "name": "Partial opponents mode active (--allow-partial-opponents)",
                    "actual": f"Missing: {', '.join(missing_opps)}",
                    "passed": True,
                }
            )
        g3_pass = all(c["passed"] for c in g3_checks)

    # Gate 4: Tiered stop-loss triage
    if c_ours["psnr_db"] < 24.0:
        disposition = "FAIL [FALLBACK]"
        g4_msg = (
            f"Clean PSNR={c_ours['psnr_db']:.2f} dB < 24.00 dB -> "
            "Fallback: stay on DiffAIM with reduced scope (Dual-Margin + Static Uniform or pruned proxies)."
        )
        g4_pass = False
    elif g1_pass and g2_pass and g3_pass:
        disposition = "PASS [GO]"
        g4_msg = "All 3 technical gates passed -> Freeze hyperparameters and launch Stage 2 CelebA-HQ 500."
        g4_pass = True
    elif missing_opps and not allow_partial_opponents:
        disposition = "FAIL [INCOMPLETE_OPPONENTS]"
        g4_msg = (
            f"Missing opponents ({', '.join(missing_opps)}); "
            "supply all 7 strategies or pass --allow-partial-opponents."
        )
        g4_pass = False
    else:
        disposition = "FAIL [CALIBRATE]"
        min_dsr_gain = min(purify_dsr_gains)
        g4_msg = (
            f"Quality safe (PSNR={c_ours['psnr_db']:.2f} dB >= 24.00 dB), "
            f"min purification DSR gain={min_dsr_gain:+.2f}% -> "
            "Run 12h calibration on micro-grid lambda_src in {1.2, 1.5} x eta_q in {0.05, 0.10, 0.20}."
        )
        g4_pass = False

    gates = [
        {"id": 1, "title": "Gate 1: Clean 迁移与无伪影底线", "passed": g1_pass, "checks": g1_checks},
        {"id": 2, "title": "Gate 2: 三档流形净化实质性逆转崩塌", "passed": g2_pass, "checks": g2_checks},
        {"id": 3, "title": "Gate 3: 5x7 迷你博弈矩阵最坏列占优 (>= +3.33%)", "passed": g3_pass, "checks": g3_checks},
        {
            "id": 4,
            "title": "Gate 4: 分级止损响应预案",
            "passed": g4_pass,
            "checks": [{"name": disposition, "actual": g4_msg, "passed": g4_pass}],
        },
    ]

    return {
        "overall_status": "PASS" if (g1_pass and g2_pass and g3_pass and g4_pass) else "FAIL",
        "disposition": disposition,
        "gates": gates,
    }


def format_matrix_markdown(
    rows: Dict[str, Dict[str, Dict[str, Any]]],
    lp_result: Optional[Dict[str, Any]],
    gate_report: Dict[str, Any],
    blackbox_target: str,
    num_images: int,
    lp_row_names: List[str],
) -> str:
    """Render the full 5x7 (+ v*) payoff matrix, LP details, and 4-gate report."""
    lines: List[str] = [
        f"# 5×7 博弈收益矩阵与 12.02 通关判定报告（`N = {num_images}`，留出黑盒 `{blackbox_target} @ FAR=0.01`）",
        "",
        f"- **生成时间**：{now_beijing_iso()}",
        "- **汇报口径**：每个单元格汇报 `DSR / 双达标率 (ISR ∧ DSR)`（百分比，`FAR = 0.01`）；`Worst-Case Min` 为 5 列标准反制中的最小值。",
        "",
        "## 1. 博弈收益矩阵（`DSR / 双达标率`，`%`）",
        "",
        "| 策略 \\ 反制 | Clean | SD Img2Img (s=0.15) | SD Img2Img (s=0.25) | SD Img2Img (s=0.35) | 0.85x Crop+Resize + JPEG Q=30 | **Worst-Case Min** ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for name in CANONICAL_STRATEGY_ORDER:
        if name == "Offline-LP Equilibrium (v*)":
            if lp_result is None:
                continue
            dsr_cols = lp_result["dsr"]["col_payoffs"]
            dual_cols = lp_result["dual"]["col_payoffs"]
            cells = [f"{d:.2f}% / {b:.2f}%" for d, b in zip(dsr_cols, dual_cols)]
            wc_cell = f"**{lp_result['dsr']['v_star']:.2f}% / {lp_result['dual']['v_star']:.2f}%**"
            lines.append(f"| Offline-LP Equilibrium ($v^*$) | {' | '.join(cells)} | {wc_cell} |")
        elif name in rows:
            r = rows[name]
            cells = [f"{r[c]['dsr_001']:.2f}% / {r[c]['dual_001']:.2f}%" for c in COLUMN_ORDER]
            wc_dsr = min(r[c]["dsr_001"] for c in COLUMN_ORDER)
            wc_dual = min(r[c]["dual_001"] for c in COLUMN_ORDER)
            disp_name = f"**{name} (Ours)**" if name == "SaddleGame-DiffAIM" else name
            lines.append(
                f"| {disp_name} | {' | '.join(cells)} | **{wc_dsr:.2f}% / {wc_dual:.2f}%** |"
            )

    if lp_result is not None:
        lines.extend(
            [
                "",
                "## 2. 离线混合纳什均衡解（`scipy.optimize.linprog`, HiGHS）",
                "",
                f"- **纯策略子矩阵行**：`{', '.join(lp_row_names)}`",
            ]
        )
        for metric_key, title in (("dsr", "DSR (%)"), ("dual", "双达标率 (%)")):
            sub = lp_result[metric_key]
            p_str = ", ".join(
                f"{rn}: {w:.4f}" for rn, w in zip(lp_row_names, sub["p_star"])
            )
            q_str = ", ".join(
                f"{COLUMN_SHORT_LABELS[c]}: {w:.4f}" for c, w in zip(COLUMN_ORDER, sub["q_star"])
            )
            lines.append(
                f"- **{title}**：$v^* = {sub['v_star']:.4f}\\%$（对偶间隙 `{sub['duality_gap']:.2e}`）"
            )
            lines.append(f"  - 防御方最优混合分布 $p^*$：`{p_str}`")
            lines.append(f"  - 攻击方最坏反制分布 $q^*$：`{q_str}`")
    else:
        lines.extend(
            [
                "",
                "## 2. 离线混合纳什均衡解",
                "",
                f"- 未求解（缺少纯策略子矩阵行：`{', '.join(lp_row_names)}`）。",
            ]
        )

    lines.extend(
        [
            "",
            f"## 3. 12.02 四条硬性通关判据自动判定：**{gate_report['overall_status']}**（`{gate_report['disposition']}`）",
            "",
        ]
    )
    if gate_report.get("note"):
        lines.append(f"> {gate_report['note']}")
        lines.append("")

    for gate in gate_report.get("gates", []):
        status_tag = "PASS" if gate["passed"] else "FAIL"
        lines.append(f"### {gate['title']} — **{status_tag}**")
        lines.append("")
        for chk in gate["checks"]:
            tag = "PASS" if chk["passed"] else "FAIL"
            lines.append(f"- **[{tag}]** {chk['name']} -> `{chk['actual']}`")
        lines.append("")

    return "\n".join(lines)


def evaluate_strategies(
    strategy_dirs: Dict[str, Path],
    dataset_dir: Path,
    diffaim_repo: Path,
    pretrained_dir: Path,
    sd_model_path: str,
    target_image: str,
    blackbox_target: str,
    start_idx: int,
    num_images: int,
    seed: int,
    batch_size: int,
    purify_steps: int,
    purify_guidance_scale: float,
    purify_cpu_offload: bool,
    device: torch.device,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run two-phase 8 GB VRAM-safe evaluation across all provided strategy dirs."""
    src_dir = dataset_dir / "src"
    tgt_dir = dataset_dir / "target"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")
    if not tgt_dir.is_dir():
        raise FileNotFoundError(f"Target directory not found: {tgt_dir}")

    tgt_path = tgt_dir / target_image
    if not tgt_path.is_file():
        raise FileNotFoundError(f"Target image not found: {tgt_path}")

    stems = [f"{i:05d}" for i in range(start_idx, start_idx + num_images)]
    indices = [int(s) if s.isdigit() else (start_idx + pos) for pos, s in enumerate(stems)]
    src_paths = resolve_matched_paths(src_dir, stems)

    resolved_dirs: Dict[str, Path] = {}
    adv_paths_by_strat: Dict[str, List[Path]] = {}
    hashes_by_strat: Dict[str, str] = {}
    cached_results: Dict[str, Dict[str, Any]] = {}
    uncached_names: List[str] = []

    for name, raw_dir in strategy_dirs.items():
        r_dir = resolve_strategy_image_dir(raw_dir, blackbox_target, stems)
        resolved_dirs[name] = r_dir
        adv_paths = resolve_matched_paths(r_dir, stems)
        adv_paths_by_strat[name] = adv_paths
        sig = sha256_files([*adv_paths, *src_paths, tgt_path])
        hashes_by_strat[name] = sig

        if cache_dir is not None:
            cache_file = cache_dir / f"{name.replace('/', '_')}_{blackbox_target}_{num_images}.json"
            if cache_file.is_file():
                try:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    c_meta = cached.get("meta", {})
                    if (
                        c_meta.get("input_sha256") == sig
                        and c_meta.get("seed") == seed
                        and c_meta.get("purify_steps") == purify_steps
                        and c_meta.get("purify_guidance_scale") == purify_guidance_scale
                    ):
                        cached_results[name] = cached
                        print(f"[Cache Hit] {name} loaded from {cache_file}", flush=True)
                        continue
                except Exception:
                    pass
        uncached_names.append(name)

    if not uncached_names:
        return cached_results

    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    # Load reference PILs
    first_adv = Image.open(adv_paths_by_strat[uncached_names[0]][0]).convert("RGB")
    image_size = first_adv.size[0]
    if first_adv.size[0] != first_adv.size[1]:
        raise ValueError(f"Expected square images, got {first_adv.size}")

    src_pils = [load_square_pil(p, target_size=image_size) for p in src_paths]
    tgt_pil = load_square_pil(tgt_path, target_size=image_size)
    adv_pils_by_strat: Dict[str, List[Image.Image]] = {
        name: [load_square_pil(p, target_size=image_size) for p in adv_paths_by_strat[name]]
        for name in uncached_names
    }

    # Phase 1: SD v1.5 fp16 Img2Img purification BEFORE loading FR/LPIPS models
    purified_by_strat: Dict[str, Dict[str, List[Image.Image]]] = {
        name: {} for name in uncached_names
    }
    print(f"[Phase 1] Loading SD v1.5 Img2Img (fp16) from {sd_model_path} ...", flush=True)
    pipe = build_sd15_purify_pipeline(
        sd_model_path=sd_model_path,
        device=device,
        cpu_offload=purify_cpu_offload,
    )
    for name in uncached_names:
        for col_key, strength in PURIFY_STRENGTHS.items():
            print(f"[Phase 1] {name} -> {col_key} (strength={strength:.2f})", flush=True)
            purified_by_strat[name][col_key] = run_sd15_purify_with_pipe(
                pipe=pipe,
                images=adv_pils_by_strat[name],
                device=device,
                strength=strength,
                num_inference_steps=purify_steps,
                guidance_scale=purify_guidance_scale,
                prompt="",
                seed=seed,
                indices=indices,
            )

    del pipe
    free_cuda()
    if device.type == "cuda":
        alloc_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
        assert alloc_mb < 32.0, f"SD VRAM not released before Phase 2: {alloc_mb:.1f} MiB"
        print(f"[Phase 1 -> Phase 2] SD VRAM freed (allocated={alloc_mb:.1f} MiB)", flush=True)

    # Phase 2: Load fp32 FR models + fp32 LPIPS(Alex)
    print(f"[Phase 2] Loading 4 FR models + LPIPS(Alex) in fp32 from {pretrained_dir} ...", flush=True)
    fr_models, resize_layers = load_fr_models(diffaim_repo, pretrained_dir, device)
    lpips_fn = load_lpips_model(device)

    tgt_feats = extract_features_batched(
        [pil_to_neg1_1_tensor(tgt_pil)], fr_models, resize_layers, device, batch_size=1
    )
    src_feats = extract_features_batched(
        [pil_to_neg1_1_tensor(im) for im in src_pils],
        fr_models,
        resize_layers,
        device,
        batch_size=batch_size,
    )

    results_out: Dict[str, Dict[str, Any]] = dict(cached_results)
    for name in uncached_names:
        adv_pils = adv_pils_by_strat[name]
        col_pils: Dict[str, List[Image.Image]] = {
            "clean": adv_pils,
            "sd15_s015": purified_by_strat[name]["sd15_s015"],
            "sd15_s025": purified_by_strat[name]["sd15_s025"],
            "sd15_s035": purified_by_strat[name]["sd15_s035"],
            "crop085_jpeg30": [
                apply_crop_resize_jpeg(im, crop_scale=0.85, target_size=image_size, quality=30)
                for im in adv_pils
            ],
        }

        columns_data: Dict[str, Any] = {}
        for col_key in COLUMN_ORDER:
            pils = col_pils[col_key]
            feats = extract_features_batched(
                [pil_to_neg1_1_tensor(im) for im in pils],
                fr_models,
                resize_layers,
                device,
                batch_size=batch_size,
            )
            fr_metrics = compute_metrics_from_features(
                feats, src_feats, tgt_feats, stems, blackbox_target
            )
            q_summary, q_per_img = compute_quality_stats(
                pils, src_pils, lpips_fn, device, batch_size=batch_size
            )
            columns_data[col_key] = {
                "label": COLUMN_LABELS[col_key],
                "quality_vs_src": q_summary,
                "per_image_quality_vs_src": q_per_img,
                **fr_metrics,
            }
            bm = fr_metrics["models"][blackbox_target]
            print(
                f"[Evaluated] {name:18s} | {col_key:14s} | "
                f"IR152 ISR={bm['isr_pct']['far_0.01']:6.2f}% "
                f"DSR={bm['dsr_pct']['far_0.01']:6.2f}% "
                f"Dual={bm['both_isr_dsr_pct']['far_0.01']:6.2f}% | "
                f"PSNR={q_summary['mean_psnr_db']:.2f} LPIPS={q_summary['mean_lpips_alex']:.4f}",
                flush=True,
            )

        peak_alloc = (
            round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            if device.type == "cuda"
            else 0.0
        )
        peak_res = (
            round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
            if device.type == "cuda"
            else 0.0
        )

        strat_record = {
            "meta": {
                "strategy": name,
                "evaluated_at": now_beijing_iso(),
                "device": str(device),
                "gpu_name": gpu_name,
                "peak_allocated_mib": peak_alloc,
                "peak_reserved_mib": peak_res,
                "adv_dir": str(resolved_dirs[name]),
                "src_dir": str(src_dir.resolve()),
                "target_image": tgt_path.name,
                "blackbox_target_model": blackbox_target,
                "num_images": num_images,
                "first_id": stems[0],
                "last_id": stems[-1],
                "image_size": image_size,
                "seed": seed,
                "purify_steps": purify_steps,
                "purify_guidance_scale": purify_guidance_scale,
                "thresholds": FR_THRESHOLDS,
                "input_sha256": hashes_by_strat[name],
            },
            "columns": columns_data,
        }
        results_out[name] = strat_record

        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / f"{name.replace('/', '_')}_{blackbox_target}_{num_images}.json"
            cache_file.write_text(
                json.dumps(strat_record, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )

    del fr_models, resize_layers, lpips_fn, tgt_feats, src_feats
    free_cuda()
    return results_out


def run_self_test() -> None:
    """Fast deterministic unit & integration self-tests (CPU-only safe)."""
    import tempfile

    # 1. Crop+Resize+JPEG transform sanity
    dummy = Image.fromarray(np.full((512, 512, 3), 128, dtype=np.uint8), mode="RGB")
    out = apply_crop_resize_jpeg(dummy, crop_scale=0.85, target_size=512, quality=30)
    assert out.size == (512, 512) and out.mode == "RGB"
    arr = np.asarray(out, dtype=np.int32)
    assert np.max(np.abs(arr - 128)) <= 4, f"Unexpected JPEG constant color drift: {arr.min()}..{arr.max()}"

    # 2. Metric definitions: ISR (cos_tgt > tau), DSR (cos_src <= tau), Dual (ISR && DSR)
    tau = FR_THRESHOLDS["IR152"]["far_0.01"]
    c_f = torch.tensor(
        [
            [1.0, 0.0],  # tgt=1.0 (>tau), src=0.0 (<=tau) -> ISR=1, DSR=1, Dual=1
            [1.0, 0.0],  # tgt=1.0 (>tau), src=1.0 (>tau)  -> ISR=1, DSR=0, Dual=0
            [0.0, 1.0],  # tgt=0.0 (<=tau), src=0.0 (<=tau) -> ISR=0, DSR=1, Dual=0
            [0.0, 1.0],  # tgt=0.0 (<=tau), src=1.0 (>tau) -> ISR=0, DSR=0, Dual=0
        ]
    )
    t_f = torch.tensor([[1.0, 0.0]])
    s_f = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    m = compute_metrics_from_features(
        {k: c_f for k in MODEL_ORDER},
        {k: s_f for k in MODEL_ORDER},
        {k: t_f for k in MODEL_ORDER},
        ["0", "1", "2", "3"],
        "IR152",
    )["models"]["IR152"]
    assert m["isr_pct"]["far_0.01"] == 50.0
    assert m["dsr_pct"]["far_0.01"] == 50.0
    assert m["both_isr_dsr_pct"]["far_0.01"] == 25.0
    assert tau == 0.166788

    # 3. SciPy linprog strong duality on matching pennies & 4x5 matrix
    mp_res = solve_zero_sum_lp(np.array([[100.0, 0.0], [0.0, 100.0]]))
    assert abs(mp_res["v_star"] - 50.0) < 1e-6
    assert abs(mp_res["p_star"][0] - 0.5) < 1e-6

    payoff_4x5 = np.array(
        [
            [80.0, 40.0, 20.0, 10.0, 50.0],
            [60.0, 80.0, 50.0, 30.0, 40.0],
            [50.0, 60.0, 80.0, 70.0, 30.0],
            [60.0, 40.0, 30.0, 20.0, 90.0],
        ]
    )
    lp_4x5 = solve_zero_sum_lp(payoff_4x5)
    assert lp_4x5["duality_gap"] < 1e-6
    assert lp_4x5["v_star"] >= np.max(np.min(payoff_4x5, axis=1)) - 1e-6

    # 4. 4-Gate PASS / CALIBRATE / FALLBACK / +3.33% boundary checks
    def make_row(clean_dual: float, s_dsr: float, s_dual: float, wc_val: float, psnr: float = 26.0) -> Dict[str, Dict[str, Any]]:
        return {
            "clean": {
                "cos_tgt": 0.30, "cos_src": 0.05,
                "isr_001": 86.6666667, "dsr_001": 80.0, "dual_001": clean_dual,
                "isr_cnt_001": 26, "dsr_cnt_001": 24, "dual_cnt_001": int(round(clean_dual * 0.3)),
                "psnr_db": psnr, "ssim": 0.78, "lpips_alex": 0.042,
            },
            "sd15_s015": {"cos_tgt": 0.28, "cos_src": 0.10, "isr_001": 85.0, "dsr_001": s_dsr, "dual_001": s_dual, "psnr_db": 24.5, "ssim": 0.71, "lpips_alex": 0.06},
            "sd15_s025": {"cos_tgt": 0.26, "cos_src": 0.12, "isr_001": 80.0, "dsr_001": s_dsr - 5.0, "dual_001": s_dual - 5.0, "psnr_db": 23.7, "ssim": 0.68, "lpips_alex": 0.07},
            "sd15_s035": {"cos_tgt": 0.24, "cos_src": 0.14, "isr_001": 75.0, "dsr_001": s_dsr - 10.0, "dual_001": s_dual - 10.0, "psnr_db": 22.8, "ssim": 0.65, "lpips_alex": 0.08},
            "crop085_jpeg30": {"cos_tgt": 0.25, "cos_src": 0.12, "isr_001": 80.0, "dsr_001": wc_val, "dual_001": wc_val, "psnr_db": 24.0, "ssim": 0.70, "lpips_alex": 0.06},
        }

    base_r = make_row(70.0, 50.0, 46.6667, 20.0)
    base_r["sd15_s025"]["dsr_001"] = 36.6667
    base_r["sd15_s025"]["dual_001"] = 26.6667
    base_r["sd15_s035"]["dsr_001"] = 26.6667
    base_r["sd15_s035"]["dual_001"] = 16.6667
    base_r["sd15_s035"]["cos_tgt"] = 0.21
    base_r["sd15_s035"]["cos_src"] = 0.23

    opp_r = make_row(70.0, 60.0, 56.6667, 46.6667)
    synth_rows = {
        "DiffAIM": base_r,
        "Pure-T1": opp_r,
        "Pure-T2": opp_r,
        "Pure-T3": opp_r,
        "Pure-T4": opp_r,
        "Static-All": opp_r,
        "SaddleGame-DiffAIM": make_row(66.6667, 70.0, 63.3333, 50.0),
    }
    synth_rows["SaddleGame-DiffAIM"]["sd15_s025"]["dsr_001"] = 60.0
    synth_rows["SaddleGame-DiffAIM"]["sd15_s025"]["dual_001"] = 53.3333
    synth_rows["SaddleGame-DiffAIM"]["sd15_s035"]["dsr_001"] = 53.3333
    synth_rows["SaddleGame-DiffAIM"]["sd15_s035"]["dual_001"] = 50.0
    synth_lp = {
        "dsr": {"v_star": 46.6667, "p_star": [0.25]*4, "q_star": [0.2]*5, "duality_gap": 0.0, "col_payoffs": [46.6667]*5},
        "dual": {"v_star": 46.6667, "p_star": [0.25]*4, "q_star": [0.2]*5, "duality_gap": 0.0, "col_payoffs": [46.6667]*5},
    }
    res_go = evaluate_4_gates(synth_rows, base_r, synth_lp, num_images=30)
    assert res_go["disposition"] == "PASS [GO]", res_go

    # Equal worst-case (margin = 0.00% < +3.33%) must FAIL [CALIBRATE]
    synth_rows_tie = dict(synth_rows)
    synth_rows_tie["SaddleGame-DiffAIM"] = make_row(66.6667, 70.0, 63.3333, 46.6667)
    synth_rows_tie["SaddleGame-DiffAIM"]["sd15_s025"]["dsr_001"] = 60.0
    synth_rows_tie["SaddleGame-DiffAIM"]["sd15_s025"]["dual_001"] = 53.3333
    synth_rows_tie["SaddleGame-DiffAIM"]["sd15_s035"]["dsr_001"] = 53.3333
    synth_rows_tie["SaddleGame-DiffAIM"]["sd15_s035"]["dual_001"] = 50.0
    res_tie = evaluate_4_gates(synth_rows_tie, base_r, synth_lp, num_images=30)
    assert res_tie["disposition"] == "FAIL [CALIBRATE]", res_tie

    # Low PSNR (< 24.0 dB) must FAIL [FALLBACK]
    synth_rows_low = dict(synth_rows)
    synth_rows_low["SaddleGame-DiffAIM"] = make_row(66.6667, 70.0, 63.3333, 50.0, psnr=23.5)
    res_fb = evaluate_4_gates(synth_rows_low, base_r, synth_lp, num_images=30)
    assert res_fb["disposition"] == "FAIL [FALLBACK]", res_fb

    # 5. Baseline Markdown export & round-trip parser test
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        dummy_eval = {
            "meta": {
                "evaluated_at": "2026-11-29T18:00:00+08:00",
                "device": "cpu",
                "gpu_name": "SelfTest",
                "peak_allocated_mib": 0.0,
                "peak_reserved_mib": 0.0,
                "adv_dir": "dummy",
                "src_dir": "dummy",
                "target_image": "085807.jpg",
                "blackbox_target_model": "IR152",
                "num_images": 30,
                "first_id": "00000",
                "last_id": "00029",
                "image_size": 512,
                "seed": 42,
            },
            "columns": {},
        }
        for col in COLUMN_ORDER:
            dummy_eval["columns"][col] = {
                "label": COLUMN_LABELS[col],
                "quality_vs_src": {"mean_psnr_db": 25.5, "mean_ssim": 0.76, "mean_lpips_alex": 0.045},
                "per_image_quality_vs_src": [{"psnr_db": 25.5, "ssim": 0.76, "lpips_alex": 0.045}],
                "models": {
                    m: {
                        "num_images": 30,
                        "mean_cos_tgt": 0.25, "std_cos_tgt": 0.05,
                        "mean_cos_src": 0.12, "std_cos_src": 0.04,
                        "mean_cos_tgt_raw": 0.25, "mean_cos_src_raw": 0.12,
                        "isr_pct": {"far_0.01": 90.0, "far_0.1": 96.67},
                        "dsr_pct": {"far_0.01": 50.0, "far_0.1": 20.0},
                        "both_isr_dsr_pct": {"far_0.01": 46.67, "far_0.1": 20.0},
                        "isr_raw": {"far_0.01": 90.0, "far_0.1": 96.6667},
                        "dsr_raw": {"far_0.01": 50.0, "far_0.1": 20.0},
                        "both_raw": {"far_0.01": 46.6667, "far_0.1": 20.0},
                        "isr_cnt": {"far_0.01": 27, "far_0.1": 29},
                        "dsr_cnt": {"far_0.01": 15, "far_0.1": 6},
                        "both_cnt": {"far_0.01": 14, "far_0.1": 6},
                    }
                    for m in MODEL_ORDER
                },
                "per_image": [{"id": "00000", "models": {m: {"cos_tgt": 0.25, "cos_src": 0.12} for m in MODEL_ORDER}}],
            }
        md_out = tmp_p / "baseline.md"
        export_baseline_artifacts(dummy_eval, "IR152", md_out, tmp_p / "work")
        reparsed = parse_baseline_md(md_out, num_images=30)
        assert abs(reparsed["clean"]["dual_001"] - 46.6667) < 1e-3
        assert reparsed["clean"]["isr_cnt_001"] == 27

    if DEFAULT_BASELINE_MD.is_file():
        live_parsed = parse_baseline_md(DEFAULT_BASELINE_MD, num_images=30)
        assert len(live_parsed) == len(COLUMN_ORDER)
        print(f"[Self-test] Parsed existing baseline MD cleanly: {DEFAULT_BASELINE_MD}", flush=True)

    print(
        "[Self-test] All checks passed (Crop+JPEG, ISR/DSR/Dual thresholds, "
        "LP strong duality, 4-gate PASS/CALIBRATE/FALLBACK/+3.33% margin, MD round-trip).",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="30-image DiffAIM baseline lock, 5x7 payoff matrix, LP Nash v*, and 12.02 4-gate evaluator."
    )
    parser.add_argument("--diffaim", type=Path, default=None, help="Path to DiffAIM generated images dir.")
    parser.add_argument("--pure-t1", type=Path, default=None, help="Path to Pure-T1 generated images dir.")
    parser.add_argument("--pure-t2", type=Path, default=None, help="Path to Pure-T2 generated images dir.")
    parser.add_argument("--pure-t3", type=Path, default=None, help="Path to Pure-T3 generated images dir.")
    parser.add_argument("--pure-t4", type=Path, default=None, help="Path to Pure-T4 generated images dir.")
    parser.add_argument("--static-all", type=Path, default=None, help="Path to Static-All generated images dir.")
    parser.add_argument("--saddlegame", type=Path, default=None, help="Path to SaddleGame-DiffAIM generated images dir.")
    parser.add_argument(
        "--strategy",
        nargs="+",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Additional strategy directories in NAME=DIR format (aliases supported).",
    )
    parser.add_argument(
        "--baseline-md",
        type=Path,
        default=DEFAULT_BASELINE_MD,
        help="Path to locked DiffAIM_30 baseline Markdown (used when --diffaim is omitted or for consistency check).",
    )
    parser.add_argument(
        "--export-baseline-md",
        type=Path,
        default=None,
        help="Export DiffAIM_30 paired baseline Markdown to this path (requires --diffaim).",
    )
    parser.add_argument(
        "--baseline-work-dir",
        type=Path,
        default=DEFAULT_BASELINE_WORK,
        help="Directory to write DiffAIM_30 results.json and per_image.csv when exporting baseline.",
    )
    parser.add_argument("--diffaim-repo", type=Path, default=DEFAULT_REPO, help="DiffAIM repo path (read-only).")
    parser.add_argument("--pretrained-dir", type=Path, default=None, help="Override FR pretrained weights dir.")
    parser.add_argument("--sd-model-path", type=str, default="", help="Override SD v1.5 local path.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET, help="Dataset dir with src/ and target/.")
    parser.add_argument("--target-image", type=str, default="085807.jpg", help="Target filename in <dataset>/target/.")
    parser.add_argument("--blackbox-target", type=str, default="IR152", choices=MODEL_ORDER)
    parser.add_argument("--start-idx", type=int, default=0, help="Starting integer index (default 0 -> 00000).")
    parser.add_argument("--num-images", type=int, default=30, help="Number of paired images (default 30).")
    parser.add_argument("--seed", type=int, default=42, help="Base seed for per-image purification (seed + idx).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for FR and LPIPS inference.")
    parser.add_argument("--purify-steps", type=int, default=50)
    parser.add_argument("--purify-guidance-scale", type=float, default=1.0)
    parser.add_argument("--purify-cpu-offload", action="store_true")
    parser.add_argument(
        "--lp-rows",
        nargs="+",
        default=DEFAULT_LP_ROWS,
        help="Strategy names forming the pure-strategy submatrix for Offline-LP v*.",
    )
    parser.add_argument("--allow-partial-opponents", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional per-strategy JSON cache directory.")
    parser.add_argument("--output-md", type=Path, default=None, help="Path to write matrix & gate Markdown report.")
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write full matrix & gate JSON.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--self-test", action="store_true", help="Run fast deterministic self-tests and exit.")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    strategy_dirs: Dict[str, Path] = {}
    explicit_map = {
        "DiffAIM": args.diffaim,
        "Pure-T1": args.pure_t1,
        "Pure-T2": args.pure_t2,
        "Pure-T3": args.pure_t3,
        "Pure-T4": args.pure_t4,
        "Static-All": args.static_all,
        "SaddleGame-DiffAIM": args.saddlegame,
    }
    for name, path in explicit_map.items():
        if path is not None:
            strategy_dirs[name] = path

    for group in args.strategy:
        for item in group:
            if "=" not in item:
                raise ValueError(f"--strategy expects NAME=DIR, got {item!r}")
            raw_n, raw_d = item.split("=", 1)
            strategy_dirs[canonicalize_strategy_name(raw_n)] = Path(raw_d)

    if args.export_baseline_md is not None and "DiffAIM" not in strategy_dirs:
        raise ValueError("--export-baseline-md requires --diffaim <dir>.")

    diffaim_repo = args.diffaim_repo.resolve()
    pretrained_dir = args.pretrained_dir.resolve() if args.pretrained_dir else (diffaim_repo / "pretrained")
    sd_model_path = args.sd_model_path or str(pretrained_dir / "stable-diffusion-v1-5")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    raw_evals: Dict[str, Dict[str, Any]] = {}
    if strategy_dirs:
        raw_evals = evaluate_strategies(
            strategy_dirs=strategy_dirs,
            dataset_dir=args.dataset_dir.resolve(),
            diffaim_repo=diffaim_repo,
            pretrained_dir=pretrained_dir,
            sd_model_path=sd_model_path,
            target_image=args.target_image,
            blackbox_target=args.blackbox_target,
            start_idx=args.start_idx,
            num_images=args.num_images,
            seed=args.seed,
            batch_size=args.batch_size,
            purify_steps=args.purify_steps,
            purify_guidance_scale=args.purify_guidance_scale,
            purify_cpu_offload=args.purify_cpu_offload,
            device=device,
            cache_dir=args.cache_dir.resolve() if args.cache_dir else None,
        )

    if args.export_baseline_md is not None:
        export_baseline_artifacts(
            raw_evals["DiffAIM"],
            args.blackbox_target,
            args.export_baseline_md.resolve(),
            args.baseline_work_dir.resolve(),
        )
        print(f"[Saved Baseline MD] {args.export_baseline_md.resolve()}", flush=True)
        print(f"[Saved Baseline Work] {args.baseline_work_dir.resolve()}", flush=True)

    matrix_rows: Dict[str, Dict[str, Dict[str, Any]]] = {
        name: extract_blackbox_summary_from_eval(ev, args.blackbox_target)
        for name, ev in raw_evals.items()
    }

    baseline_rows: Optional[Dict[str, Dict[str, Any]]] = None
    if "DiffAIM" in matrix_rows:
        baseline_rows = matrix_rows["DiffAIM"]
        if args.export_baseline_md is None and args.baseline_md and args.baseline_md.is_file():
            md_parsed = parse_baseline_md(args.baseline_md, num_images=args.num_images)
            verify_baseline_consistency(baseline_rows, md_parsed)
            print(f"[Verified] Fresh DiffAIM matches {args.baseline_md}", flush=True)
    elif args.baseline_md and args.baseline_md.is_file():
        baseline_rows = parse_baseline_md(args.baseline_md, num_images=args.num_images)
        matrix_rows["DiffAIM"] = baseline_rows
        print(f"[Loaded Baseline MD] {args.baseline_md}", flush=True)

    if not matrix_rows:
        raise RuntimeError(
            "Nothing to evaluate. Provide strategy directories (e.g. --diffaim, --saddlegame) or an existing --baseline-md."
        )

    lp_row_names = [canonicalize_strategy_name(n) for n in args.lp_rows]
    lp_result: Optional[Dict[str, Any]] = None
    if all(rn in matrix_rows for rn in lp_row_names):
        mat_dsr = np.array(
            [[matrix_rows[rn][c]["dsr_001"] for c in COLUMN_ORDER] for rn in lp_row_names],
            dtype=np.float64,
        )
        mat_dual = np.array(
            [[matrix_rows[rn][c]["dual_001"] for c in COLUMN_ORDER] for rn in lp_row_names],
            dtype=np.float64,
        )
        lp_result = {
            "lp_rows": lp_row_names,
            "dsr": solve_zero_sum_lp(mat_dsr),
            "dual": solve_zero_sum_lp(mat_dual),
        }

    gate_report = evaluate_4_gates(
        rows=matrix_rows,
        baseline_rows=baseline_rows,
        lp_result=lp_result,
        num_images=args.num_images,
        allow_partial_opponents=args.allow_partial_opponents,
    )

    md_report = format_matrix_markdown(
        rows=matrix_rows,
        lp_result=lp_result,
        gate_report=gate_report,
        blackbox_target=args.blackbox_target,
        num_images=args.num_images,
        lp_row_names=lp_row_names,
    )

    if args.output_md is not None:
        out_md = args.output_md.resolve()
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_report, encoding="utf-8")
        print(f"[Saved Matrix MD] {out_md}", flush=True)

    if args.output_json is not None:
        out_json = args.output_json.resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "evaluated_at": now_beijing_iso(),
            "blackbox_target": args.blackbox_target,
            "num_images": args.num_images,
            "matrix_rows": matrix_rows,
            "offline_lp": lp_result,
            "gate_report": gate_report,
            "raw_evals": raw_evals,
        }
        out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(f"[Saved Matrix JSON] {out_json}", flush=True)

    print("\n" + md_report)


if __name__ == "__main__":
    main()
