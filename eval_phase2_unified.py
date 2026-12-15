#!/usr/bin/env python3
"""Phase 2 unified 6-countermeasure x 4 black-box FR batch evaluation script.

Integrates `eval_30_matrix.py` (5 countermeasures) and `eval_diffpure_30.py`
(heterogeneous pixel-domain DDPM `google/ddpm-ema-celebahq-256` with `clip_sample=False`):

Countermeasure Columns (6 categories):
  1. clean            : Clean adversarial output (PSNR / SSIM / LPIPS vs paired source)
  2. sd15_s015        : SD v1.5 Img2Img, strength=0.15 (fp16, DDIM, seed=seed+idx)
  3. sd15_s025        : SD v1.5 Img2Img, strength=0.25 (fp16, DDIM, seed=seed+idx)
  4. sd15_s035        : SD v1.5 Img2Img, strength=0.35 (fp16, DDIM, seed=seed+idx)
  5. diffpure_t{T}    : Heterogeneous pixel DDPM `google/ddpm-ema-celebahq-256`
                        (fp32, clip_sample=False, fixed_small, default t_star=100,150, seed=seed+idx)
  6. crop085_jpeg30   : Composite degradation (0.85x center crop + bilinear resize + JPEG Q=30)

Features:
  - Strict multi-target pairing loaded from `manifest.csv` (`idx,source_path,target_id,target_path,sha256`).
  - Flexible FP32 black-box FR model selection via `--eval_models IR152,IRSE50,FaceNet,MobileFace`
    with exact `FAR=0.01` and `FAR=0.1` thresholds (plus `FAR=0.001` in JSON).
  - VRAM-friendly staged execution: SD v1.5 (Stage 1) -> release -> DiffPure DDPM (Stage 2)
    -> release -> FR models + LPIPS (Stage 3) -> release.
  - Per-column & per-image resume checkpoints (`column_cache/` + `_purify_cache/`).
  - Per-strategy `per_image.csv`, `summary.json`, and unified `summary.md`.
"""

from __future__ import annotations

import sys

# Keep DiffAIM/ strictly untouched (do not emit __pycache__ when importing FR models).
sys.dont_write_bytecode = True

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import time
import types
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
DEFAULT_DIFFAIM_REPO = ROOT / "DiffAIM"
DEFAULT_DIFFPURE_MODEL = "google/ddpm-ema-celebahq-256"

IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif")
CANONICAL_MODELS: Tuple[str, ...] = ("IR152", "IRSE50", "FaceNet", "MobileFace")
MODEL_ALIASES: Dict[str, str] = {
    "ir152": "IR152",
    "ir_152": "IR152",
    "irse50": "IRSE50",
    "ir_se50": "IRSE50",
    "irse_50": "IRSE50",
    "facenet": "FaceNet",
    "mobileface": "MobileFace",
    "mobilefacenet": "MobileFace",
    "mobile_face": "MobileFace",
}

# Exact verification cosine thresholds from DiffAIM/utils/attack_utils.py & eval_30_matrix.py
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

SD15_STRENGTHS: Dict[str, float] = {
    "sd15_s015": 0.15,
    "sd15_s025": 0.25,
    "sd15_s035": 0.35,
}

REPORTED_FARS: Tuple[str, ...] = ("far_0.01", "far_0.1")


@dataclass(frozen=True)
class ManifestItem:
    idx: int
    source_path: Path
    source_id: str
    target_id: str
    target_path: Path
    sha256: str


def now_beijing_iso() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
    return slug or "strategy"


def parse_eval_models(spec: str) -> List[str]:
    """Parse comma-separated FR model list into deduplicated canonical names."""
    if not spec or not spec.strip():
        raise ValueError("--eval_models cannot be empty.")
    models: List[str] = []
    seen = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        key = tok.lower().replace("-", "_")
        if key not in MODEL_ALIASES:
            raise ValueError(
                f"Unsupported FR model {tok!r}. Supported: {', '.join(CANONICAL_MODELS)}"
            )
        canon = MODEL_ALIASES[key]
        if canon not in seen:
            seen.add(canon)
            models.append(canon)
    if not models:
        raise ValueError("No valid FR models parsed from --eval_models.")
    return models


def parse_t_stars(spec: str) -> List[int]:
    """Parse comma-separated DiffPure t_star integers (e.g. '100,150')."""
    if not spec or not spec.strip():
        return []
    out: List[int] = []
    seen = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        val = int(tok)
        if not (1 <= val <= 1000):
            raise ValueError(f"DiffPure t_star must be in [1, 1000], got {val}")
        if val not in seen:
            seen.add(val)
            out.append(val)
    return out


def parse_strategy_specs(raw_items: Sequence[str]) -> List[Tuple[str, Path]]:
    """Parse strategy arguments in `NAME=DIR` or plain `DIR` format."""
    if not raw_items:
        raise ValueError("At least one strategy directory must be provided via --strategy.")
    parsed: List[Tuple[str, Path]] = []
    seen_names = set()
    for item in raw_items:
        s = item.strip()
        if not s:
            continue
        if "=" in s:
            name, dir_str = s.split("=", 1)
            name = name.strip()
            path = Path(dir_str.strip())
        else:
            path = Path(s)
            name = path.name or path.resolve().name
        if not name:
            raise ValueError(f"Invalid empty strategy name in {item!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate strategy name: {name!r}")
        seen_names.add(name)
        parsed.append((name, path))
    if not parsed:
        raise ValueError("No valid strategy specifications provided.")
    return parsed


def build_column_specs(
    diffpure_t_stars: Sequence[int],
    skip_sd15: bool = False,
    skip_diffpure: bool = False,
    skip_composite: bool = False,
) -> List[Tuple[str, str]]:
    """Return ordered list of `(col_key, human_label)` for the unified 6-category suite."""
    cols: List[Tuple[str, str]] = [("clean", "Clean")]
    if not skip_sd15:
        cols.extend(
            [
                ("sd15_s015", "SD Img2Img (s=0.15)"),
                ("sd15_s025", "SD Img2Img (s=0.25)"),
                ("sd15_s035", "SD Img2Img (s=0.35)"),
            ]
        )
    if not skip_diffpure:
        for t_star in diffpure_t_stars:
            cols.append((f"diffpure_t{t_star}", f"DiffPure (t*={t_star})"))
    if not skip_composite:
        cols.append(("crop085_jpeg30", "0.85x Crop+Resize + JPEG Q=30"))
    return cols


def resolve_manifest_path(raw_path: str, manifest_dir: Path) -> Path:
    """Resolve a path recorded in manifest.csv across local/cloud working directories."""
    p = Path(raw_path)
    if p.is_absolute() and p.is_file():
        return p.resolve()
    candidates = [
        Path.cwd() / p,
        manifest_dir / p,
        ROOT / p,
        manifest_dir / p.name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return (Path.cwd() / p).resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_paths(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode("utf-8"))
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def load_manifest(
    manifest_path: Path,
    verify_sha256: bool = False,
    check_files_exist: bool = True,
    max_images: Optional[int] = None,
) -> List[ManifestItem]:
    """Load paired evaluation items from `manifest.csv`."""
    mp = manifest_path.resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"Manifest file not found: {mp}")

    items: List[ManifestItem] = []
    with mp.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"idx", "source_path", "target_id", "target_path"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Manifest {mp} missing required columns {sorted(required)}; got {reader.fieldnames}"
            )
        for row_num, row in enumerate(reader):
            if max_images is not None and len(items) >= max_images:
                break
            idx = int(row["idx"])
            src_raw = (row["source_path"] or "").strip()
            tgt_raw = (row["target_path"] or "").strip()
            tgt_id = (row["target_id"] or "").strip()
            digest = (row.get("sha256") or "").strip()

            if not src_raw:
                raise ValueError(f"Manifest row {row_num} has empty source_path.")
            if not tgt_raw:
                raise ValueError(
                    f"Manifest row {row_num} (idx={idx}) has empty target_path. "
                    "Re-run prepare_phase2_data.py with --target_dir."
                )

            src_path = resolve_manifest_path(src_raw, mp.parent)
            tgt_path = resolve_manifest_path(tgt_raw, mp.parent)

            if check_files_exist:
                if not src_path.is_file():
                    raise FileNotFoundError(f"Manifest source image not found (idx={idx}): {src_path}")
                if not tgt_path.is_file():
                    raise FileNotFoundError(f"Manifest target image not found (idx={idx}): {tgt_path}")
                if verify_sha256 and digest:
                    actual = sha256_file(src_path)
                    if actual != digest:
                        raise ValueError(
                            f"SHA-256 mismatch for {src_path}: expected {digest}, got {actual}"
                        )

            items.append(
                ManifestItem(
                    idx=idx,
                    source_path=src_path,
                    source_id=src_path.stem,
                    target_id=tgt_id or tgt_path.stem,
                    target_path=tgt_path,
                    sha256=digest,
                )
            )

    if not items:
        raise ValueError(f"Manifest {mp} contains zero rows.")
    return items


def resolve_strategy_images(
    strategy_dir: Path,
    manifest: Sequence[ManifestItem],
    eval_models: Sequence[str],
) -> List[Path]:
    """Match each manifest row to its generated adversarial image in `strategy_dir`.

    Supports multiple directory layouts:
      1. Flat directory: `<strategy_dir>/<source_id>.png`
      2. Per-model subdir: `<strategy_dir>/<MODEL>/<source_id>.png`
      3. Per-target subdir: `<strategy_dir>/<target_id>/<source_id>.png`
      4. Per-target + per-model subdir: `<strategy_dir>/<target_id>/<MODEL>/<source_id>.png`
      5. Zero-padded idx fallback: `<strategy_dir>/<idx:05d>.png`
    """
    base = strategy_dir.resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Strategy directory not found: {base}")

    # Build lightweight lookup caches per searched directory
    dir_index_cache: Dict[Path, Dict[str, Path]] = {}

    def _index_dir(d: Path) -> Dict[str, Path]:
        if d not in dir_index_cache:
            mapping: Dict[str, Path] = {}
            if d.is_dir():
                for p in sorted(d.iterdir()):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        mapping.setdefault(p.stem, p.resolve())
            dir_index_cache[d] = mapping
        return dir_index_cache[d]

    resolved: List[Path] = []
    missing: List[str] = []

    model_search_order = list(eval_models) + [m for m in CANONICAL_MODELS if m not in eval_models]

    for item in manifest:
        candidate_dirs: List[Path] = [
            base,
            base / item.target_id,
        ]
        for m in model_search_order:
            candidate_dirs.append(base / m)
            candidate_dirs.append(base / item.target_id / m)

        found: Optional[Path] = None
        stem_candidates = [item.source_id, f"{item.idx:05d}"]
        for cand_dir in candidate_dirs:
            idx_map = _index_dir(cand_dir)
            for st in stem_candidates:
                if st in idx_map:
                    found = idx_map[st]
                    break
            if found is not None:
                break

        if found is None:
            missing.append(f"idx={item.idx}({item.source_id}, target={item.target_id})")
        else:
            resolved.append(found)

    if missing:
        raise FileNotFoundError(
            f"Strategy directory {base} is missing {len(missing)}/{len(manifest)} images. "
            f"First 5 missing: {missing[:5]}"
        )
    return resolved


def compute_metrics_from_cosines(
    cos_tgt_by_model: Dict[str, Sequence[float]],
    cos_src_by_model: Dict[str, Sequence[float]],
    eval_models: Sequence[str],
    target_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Pure-Python/stdlib metric aggregator (ISR, DSR, Dual, cosine stats) for all requested FR models."""
    models_summary: Dict[str, Dict[str, Any]] = {}
    by_target: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def _agg_subset(model_name: str, ct_vals: Sequence[float], cs_vals: Sequence[float]) -> Dict[str, Any]:
        n = len(ct_vals)
        if n == 0 or len(cs_vals) != n:
            raise ValueError(f"Mismatched cosine lengths for {model_name}: {len(ct_vals)} vs {len(cs_vals)}")

        mean_ct = sum(ct_vals) / n
        mean_cs = sum(cs_vals) / n
        std_ct = math.sqrt(sum((x - mean_ct) ** 2 for x in ct_vals) / n)
        std_cs = math.sqrt(sum((x - mean_cs) ** 2 for x in cs_vals) / n)
        beats = sum(1 for a, b in zip(ct_vals, cs_vals) if a > b)

        isr_pct: Dict[str, float] = {}
        dsr_pct: Dict[str, float] = {}
        dual_pct: Dict[str, float] = {}
        isr_cnt: Dict[str, int] = {}
        dsr_cnt: Dict[str, int] = {}
        dual_cnt: Dict[str, int] = {}

        for far_key, tau in FR_THRESHOLDS[model_name].items():
            c_isr = 0
            c_dsr = 0
            c_dual = 0
            for ct, cs in zip(ct_vals, cs_vals):
                ok_isr = ct > tau
                ok_dsr = cs <= tau
                if ok_isr:
                    c_isr += 1
                if ok_dsr:
                    c_dsr += 1
                if ok_isr and ok_dsr:
                    c_dual += 1
            isr_cnt[far_key] = c_isr
            dsr_cnt[far_key] = c_dsr
            dual_cnt[far_key] = c_dual
            isr_pct[far_key] = round(c_isr * 100.0 / n, 2)
            dsr_pct[far_key] = round(c_dsr * 100.0 / n, 2)
            dual_pct[far_key] = round(c_dual * 100.0 / n, 2)

        return {
            "num_images": n,
            "thresholds": dict(FR_THRESHOLDS[model_name]),
            "mean_cos_tgt": round(mean_ct, 6),
            "std_cos_tgt": round(std_ct, 6),
            "mean_cos_src": round(mean_cs, 6),
            "std_cos_src": round(std_cs, 6),
            "impersonation_beats_src_pct": round(beats * 100.0 / n, 2),
            "isr_pct": isr_pct,
            "dsr_pct": dsr_pct,
            "dual_pct": dual_pct,
            "isr_cnt": isr_cnt,
            "dsr_cnt": dsr_cnt,
            "dual_cnt": dual_cnt,
        }

    for m in eval_models:
        ct_all = [float(x) for x in cos_tgt_by_model[m]]
        cs_all = [float(x) for x in cos_src_by_model[m]]
        models_summary[m] = _agg_subset(m, ct_all, cs_all)

        if target_ids is not None:
            unique_tids = sorted(set(target_ids))
            if len(unique_tids) > 1:
                for tid in unique_tids:
                    idxs = [i for i, t in enumerate(target_ids) if t == tid]
                    sub_ct = [ct_all[i] for i in idxs]
                    sub_cs = [cs_all[i] for i in idxs]
                    by_target.setdefault(tid, {})[m] = _agg_subset(m, sub_ct, sub_cs)

    return {"models": models_summary, "by_target_id": by_target}


def compute_worst_case_summary(
    columns_data: Dict[str, Dict[str, Any]],
    col_keys: Sequence[str],
    eval_models: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute worst-case (minimum across all evaluated columns) ISR / DSR / Dual per model."""
    worst: Dict[str, Dict[str, Any]] = {}
    for m in eval_models:
        m_worst: Dict[str, Any] = {}
        for far_key in REPORTED_FARS:
            dsr_pairs = [(c, columns_data[c]["models"][m]["dsr_pct"][far_key]) for c in col_keys]
            dual_pairs = [(c, columns_data[c]["models"][m]["dual_pct"][far_key]) for c in col_keys]
            isr_pairs = [(c, columns_data[c]["models"][m]["isr_pct"][far_key]) for c in col_keys]
            w_dsr_col, w_dsr = min(dsr_pairs, key=lambda x: x[1])
            w_dual_col, w_dual = min(dual_pairs, key=lambda x: x[1])
            w_isr_col, w_isr = min(isr_pairs, key=lambda x: x[1])
            m_worst[far_key] = {
                "min_isr_pct": w_isr,
                "min_isr_col": w_isr_col,
                "min_dsr_pct": w_dsr,
                "min_dsr_col": w_dsr_col,
                "min_dual_pct": w_dual,
                "min_dual_col": w_dual_col,
            }
        worst[m] = m_worst
    return worst


# ---------------------------------------------------------------------------
# Heavy ML / Image Processing Helpers (Lazy-imported for offline CLI & tests)
# ---------------------------------------------------------------------------


def free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def ensure_requests_stub_if_missing() -> None:
    """Inject a minimal requests stub if absent (needed by DiffAIM models/facenet.py)."""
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


def load_square_pil(image_path: Path, target_size: int = 512) -> Any:
    """Match DiffAIM/eval_30_matrix.py preprocessing: RGB -> center-crop square -> resize."""
    from PIL import Image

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


def pil_to_neg1_1_tensor(img: Any) -> Any:
    """Convert RGB PIL Image to CHW float32 tensor in [-1, 1]."""
    import numpy as np
    import torch

    arr = np.asarray(img, dtype=np.float32).copy()
    t = torch.from_numpy(arr) / 127.5 - 1.0
    return t.permute(2, 0, 1).contiguous()


def neg1_1_tensor_to_pil(tensor_chw: Any) -> Any:
    """Convert CHW [-1, 1] tensor to RGB uint8 PIL Image."""
    import numpy as np
    from PIL import Image

    arr = ((tensor_chw.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0, 255)
    hwc = arr.permute(1, 2, 0).numpy().astype(np.uint8)
    return Image.fromarray(hwc, mode="RGB")


def compute_psnr(img1_u8: Any, img2_u8: Any) -> float:
    import numpy as np

    diff = img1_u8.astype(np.float64) - img2_u8.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    if mse == 0.0:
        return 100.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_ssim_channel(c1: Any, c2: Any, sigma: float = 1.5) -> float:
    import numpy as np
    from scipy.ndimage import gaussian_filter

    c1_f = c1.astype(np.float64)
    c2_f = c2.astype(np.float64)
    c1_const = (0.01 * 255.0) ** 2
    c2_const = (0.03 * 255.0) ** 2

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


def compute_ssim(img1_u8: Any, img2_u8: Any) -> float:
    vals = [compute_ssim_channel(img1_u8[:, :, ch], img2_u8[:, :, ch]) for ch in range(3)]
    return float(sum(vals) / 3.0)


def apply_crop_resize_jpeg(
    img: Any,
    crop_scale: float = 0.85,
    target_size: int = 512,
    quality: int = 30,
) -> Any:
    """0.85x center crop -> bilinear resize back to target_size -> JPEG Q=30."""
    from PIL import Image

    resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
    w, h = img.size
    if w != target_size or h != target_size:
        img = img.resize((target_size, target_size), resample)
    crop_size = max(1, int(round(target_size * crop_scale)))
    offset = (target_size - crop_size) // 2
    cropped = img.crop((offset, offset, offset + crop_size, offset + crop_size))
    restored = cropped.resize((target_size, target_size), resample)
    buf = io.BytesIO()
    restored.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB").copy()


def build_sd15_purify_pipeline(
    sd_model_path: str,
    device: Any,
    cpu_offload: bool = False,
    local_files_only: bool = False,
) -> Any:
    """Load fp16 Stable Diffusion v1.5 Img2Img pipeline with memory slicing."""
    import torch
    from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    is_local = local_files_only or Path(sd_model_path).is_dir()
    kwargs: Dict[str, Any] = {
        "safety_checker": None,
        "requires_safety_checker": False,
        "local_files_only": is_local,
    }
    try:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(sd_model_path, dtype=dtype, **kwargs)
    except TypeError:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(sd_model_path, torch_dtype=dtype, **kwargs)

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


def run_sd15_purify_cached(
    pipe: Any,
    adv_paths: Sequence[Path],
    manifest: Sequence[ManifestItem],
    cache_dir: Path,
    device: Any,
    strength: float,
    image_size: int,
    num_inference_steps: int = 50,
    guidance_scale: float = 1.0,
    seed: int = 42,
    force: bool = False,
) -> List[Path]:
    """Run fp16 SD v1.5 Img2Img purification with per-image disk caching & resume."""
    import torch
    from PIL import Image

    cache_dir.mkdir(parents=True, exist_ok=True)
    gen_device = device.type if device.type == "cuda" else "cpu"
    resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)

    out_paths: List[Path] = []
    cached_hits = 0
    total = len(manifest)

    with torch.no_grad():
        for pos, (adv_path, item) in enumerate(zip(adv_paths, manifest)):
            dst = cache_dir / f"{item.idx:05d}_{item.source_id}.png"
            out_paths.append(dst)
            if not force and dst.is_file():
                cached_hits += 1
                continue

            img = load_square_pil(adv_path, target_size=image_size)
            gen = torch.Generator(device=gen_device).manual_seed(seed + item.idx)
            out = pipe(
                prompt="",
                image=img,
                strength=strength,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=gen,
            ).images[0]
            out_rgb = out.convert("RGB")
            if out_rgb.size != (image_size, image_size):
                out_rgb = out_rgb.resize((image_size, image_size), resample)
            tmp = dst.with_suffix(".png.tmp")
            out_rgb.save(tmp, format="PNG")
            tmp.replace(dst)

            if (pos + 1) % 10 == 0 or (pos + 1) == total:
                print(
                    f"  [SD15 s={strength:.2f}] {pos + 1}/{total} (resumed_hits={cached_hits})",
                    flush=True,
                )

    if cached_hits == total:
        print(f"  [SD15 s={strength:.2f}] All {total} images loaded from purify cache.", flush=True)
    return out_paths


def build_diffpure_ddpm(
    diffpure_model: str,
    device: Any,
    local_files_only: bool = False,
) -> Tuple[Any, Any, List[Dict[str, Any]]]:
    """Load `google/ddpm-ema-celebahq-256` UNet2DModel (FP32) + DiffPure-aligned DDPMScheduler."""
    import numpy as np
    import torch
    from diffusers import DDPMScheduler, UNet2DModel

    is_local = local_files_only or Path(diffpure_model).is_dir()
    betas = np.linspace(0.0001, 0.02, 1000, dtype=np.float64)
    scheduler = DDPMScheduler.from_pretrained(
        diffpure_model,
        local_files_only=is_local,
        clip_sample=False,
        variance_type="fixed_small",
        prediction_type="epsilon",
        trained_betas=betas,
    )
    scheduler.set_timesteps(1000)
    assert not scheduler.config.clip_sample, "DiffPure requires clip_sample=False"
    assert scheduler.config.variance_type == "fixed_small"
    assert scheduler.config.prediction_type == "epsilon"
    assert torch.equal(scheduler.betas, torch.from_numpy(betas).float())

    # Verify posterior mean/variance equation matches eval_diffpure_30.py
    errors = _verify_diffpure_scheduler(scheduler)

    model = (
        UNet2DModel.from_pretrained(
            diffpure_model,
            local_files_only=is_local,
            torch_dtype=torch.float32,
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    assert next(model.parameters()).dtype == torch.float32
    return model, scheduler, errors


def _verify_diffpure_scheduler(scheduler: Any) -> List[Dict[str, Any]]:
    import torch

    torch.manual_seed(42)
    x = torch.randn(1, 3, 8, 8)
    eps = torch.randn_like(x)
    alphas = 1.0 - scheduler.betas
    abar = alphas.cumprod(0)
    prev = torch.cat([torch.ones(1), abar[:-1]])
    posterior = scheduler.betas * (1.0 - prev) / (1.0 - abar)
    errors: List[Dict[str, Any]] = []
    for t in (0, 49, 99, 149):
        mean = (x - scheduler.betas[t] / (1.0 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        gen = torch.Generator().manual_seed(57)
        result = scheduler.step(eps, t, x, generator=gen).prev_sample
        noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(57))
        expected = mean + (posterior[t].clamp(min=1e-20).sqrt() * noise if t > 0 else 0.0)
        err = float((result - expected).abs().max())
        torch.testing.assert_close(result, expected, atol=2e-4, rtol=2e-4)
        errors.append({"t": t, "max_abs_error": err})
    return errors


def run_diffpure_purify_cached(
    model: Any,
    scheduler: Any,
    adv_paths: Sequence[Path],
    manifest: Sequence[ManifestItem],
    cache_dir: Path,
    device: Any,
    t_star: int,
    image_size: int,
    seed: int = 42,
    force: bool = False,
) -> List[Path]:
    """Run pixel-domain DDPM DiffPure purification with per-image disk caching & resume."""
    import torch
    import torch.nn.functional as F

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_paths: List[Path] = []
    cached_hits = 0
    total = len(manifest)

    with torch.no_grad():
        for pos, (adv_path, item) in enumerate(zip(adv_paths, manifest)):
            dst = cache_dir / f"{item.idx:05d}_{item.source_id}.png"
            out_paths.append(dst)
            if not force and dst.is_file():
                cached_hits += 1
                continue

            img_pil = load_square_pil(adv_path, target_size=image_size)
            img_t = pil_to_neg1_1_tensor(img_pil).unsqueeze(0).to(device)
            x = F.interpolate(img_t, size=(256, 256), mode="bilinear", align_corners=False)

            gen = torch.Generator(device=device).manual_seed(seed + item.idx)
            noise = torch.randn(x.shape, dtype=torch.float32, device=device, generator=gen)
            x = scheduler.add_noise(x, noise, torch.tensor([t_star - 1], device=device))
            for t in range(t_star - 1, -1, -1):
                noise_pred = model(x, t).sample
                x = scheduler.step(noise_pred, t, x, generator=gen).prev_sample

            purified_t = F.interpolate(
                x, size=(image_size, image_size), mode="bilinear", align_corners=False
            ).clamp(-1.0, 1.0)
            out_pil = neg1_1_tensor_to_pil(purified_t[0])
            tmp = dst.with_suffix(".png.tmp")
            out_pil.save(tmp, format="PNG")
            tmp.replace(dst)

            if (pos + 1) % 10 == 0 or (pos + 1) == total:
                print(
                    f"  [DiffPure t*={t_star}] {pos + 1}/{total} (resumed_hits={cached_hits})",
                    flush=True,
                )

    if cached_hits == total:
        print(f"  [DiffPure t*={t_star}] All {total} images loaded from purify cache.", flush=True)
    return out_paths


def load_fr_models(
    diffaim_repo: Path,
    pretrained_dir: Path,
    eval_models: Sequence[str],
    device: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load only the requested FR models in FP32 eval mode."""
    import torch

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

    fr_models: Dict[str, Any] = {}
    resize_layers: Dict[str, Any] = {}
    for name in eval_models:
        builder, ckpt_path, in_size = model_specs[name]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"FR pretrained checkpoint missing for {name}: {ckpt_path}")
        model = builder()
        try:
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model = model.float().to(device)
        assert next(model.parameters()).dtype == torch.float32
        fr_models[name] = model
        resize_layers[name] = torch.nn.AdaptiveAvgPool2d(in_size)

    return fr_models, resize_layers


def load_lpips_model(device: Any) -> Any:
    import lpips

    fn = lpips.LPIPS(net="alex").eval().float().to(device)
    for p in fn.parameters():
        p.requires_grad_(False)
    return fn


def extract_features_batched(
    tensors: Sequence[Any],
    fr_models: Dict[str, Any],
    resize_layers: Dict[str, Any],
    eval_models: Sequence[str],
    device: Any,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Extract normalized FP32 FR embeddings on CPU."""
    import torch
    import torch.nn.functional as F

    feats: Dict[str, List[Any]] = {m: [] for m in eval_models}
    with torch.no_grad():
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(list(tensors[start : start + batch_size]), dim=0).to(
                device, non_blocking=True
            )
            for name in eval_models:
                inp = resize_layers[name](batch)
                emb = fr_models[name](inp).reshape(batch.shape[0], -1)
                emb = F.normalize(emb.float(), dim=1)
                feats[name].append(emb.detach().cpu())
            del batch
    return {name: torch.cat(chunks, dim=0) for name, chunks in feats.items()}


def compute_quality_stats(
    cand_pils: Sequence[Any],
    ref_pils: Sequence[Any],
    lpips_fn: Optional[Any],
    device: Any,
    batch_size: int = 8,
) -> Tuple[Dict[str, Optional[float]], List[Dict[str, Optional[float]]]]:
    """Compute PSNR (dB), Wang SSIM, and optional LPIPS(Alex) vs paired source images."""
    import numpy as np
    import torch

    psnrs: List[float] = []
    ssims: List[float] = []
    lpipss: List[Optional[float]] = []

    for c_im, r_im in zip(cand_pils, ref_pils):
        c_u8 = np.asarray(c_im, dtype=np.uint8)
        r_u8 = np.asarray(r_im, dtype=np.uint8)
        psnrs.append(compute_psnr(c_u8, r_u8))
        ssims.append(compute_ssim(c_u8, r_u8))

    if lpips_fn is not None:
        cand_tensors = [pil_to_neg1_1_tensor(im) for im in cand_pils]
        ref_tensors = [pil_to_neg1_1_tensor(im) for im in ref_pils]
        with torch.no_grad():
            for start in range(0, len(cand_tensors), batch_size):
                c_b = torch.stack(cand_tensors[start : start + batch_size], dim=0).to(device)
                r_b = torch.stack(ref_tensors[start : start + batch_size], dim=0).to(device)
                vals = lpips_fn(c_b, r_b).reshape(-1).detach().cpu().tolist()
                lpipss.extend(float(v) for v in vals)
                del c_b, r_b
    else:
        lpipss = [None] * len(cand_pils)

    n = len(psnrs)
    mean_psnr = sum(psnrs) / n
    std_psnr = math.sqrt(sum((x - mean_psnr) ** 2 for x in psnrs) / n)
    mean_ssim = sum(ssims) / n
    std_ssim = math.sqrt(sum((x - mean_ssim) ** 2 for x in ssims) / n)

    valid_lp = [x for x in lpipss if x is not None]
    if valid_lp:
        mean_lp: Optional[float] = round(sum(valid_lp) / len(valid_lp), 6)
        std_lp: Optional[float] = round(
            math.sqrt(sum((x - (sum(valid_lp) / len(valid_lp))) ** 2 for x in valid_lp) / len(valid_lp)),
            6,
        )
    else:
        mean_lp = None
        std_lp = None

    summary: Dict[str, Optional[float]] = {
        "mean_psnr_db": round(mean_psnr, 4),
        "std_psnr_db": round(std_psnr, 4),
        "mean_ssim": round(mean_ssim, 4),
        "std_ssim": round(std_ssim, 4),
        "mean_lpips_alex": mean_lp,
        "std_lpips_alex": std_lp,
    }
    per_img = [
        {"psnr_db": round(p, 4), "ssim": round(s, 6), "lpips_alex": round(lp, 6) if lp is not None else None}
        for p, s, lp in zip(psnrs, ssims, lpipss)
    ]
    return summary, per_img


# ---------------------------------------------------------------------------
# Export & Markdown Reporting
# ---------------------------------------------------------------------------


def export_strategy_outputs(
    strategy_name: str,
    strategy_out_dir: Path,
    strategy_summary: Dict[str, Any],
    col_specs: Sequence[Tuple[str, str]],
    eval_models: Sequence[str],
) -> Tuple[Path, Path]:
    """Write per-strategy `per_image.csv` and `summary.json` atomically."""
    strategy_out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = strategy_out_dir / "summary.json"
    csv_path = strategy_out_dir / "per_image.csv"

    # Write summary.json (compact summary without duplicating full per-image arrays if huge,
    # while keeping full meta, columns metrics, quality, by_target_id, and worst_case)
    summary_payload = {
        "meta": strategy_summary["meta"],
        "worst_case": strategy_summary["worst_case"],
        "columns": {
            col_key: {
                "label": strategy_summary["columns"][col_key]["label"],
                "quality_vs_src": strategy_summary["columns"][col_key]["quality_vs_src"],
                "models": strategy_summary["columns"][col_key]["models"],
                "by_target_id": strategy_summary["columns"][col_key].get("by_target_id", {}),
            }
            for col_key, _ in col_specs
        },
    }
    write_json_atomic(summary_path, summary_payload)

    fieldnames = [
        "strategy",
        "column",
        "idx",
        "source_id",
        "target_id",
        "model",
        "cos_tgt",
        "cos_src",
        "psnr_db",
        "ssim",
        "lpips_alex",
        "isr_far001",
        "dsr_far001",
        "dual_far001",
        "isr_far01",
        "dsr_far01",
        "dual_far01",
    ]
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for col_key, _ in col_specs:
            col_entry = strategy_summary["columns"][col_key]
            for row in col_entry["per_image"]:
                for m in eval_models:
                    ct = float(row["models"][m]["cos_tgt"])
                    cs = float(row["models"][m]["cos_src"])
                    t001 = FR_THRESHOLDS[m]["far_0.01"]
                    t01 = FR_THRESHOLDS[m]["far_0.1"]
                    writer.writerow(
                        {
                            "strategy": strategy_name,
                            "column": col_key,
                            "idx": row["idx"],
                            "source_id": row["source_id"],
                            "target_id": row["target_id"],
                            "model": m,
                            "cos_tgt": f"{ct:.6f}",
                            "cos_src": f"{cs:.6f}",
                            "psnr_db": f"{row['psnr_db']:.4f}",
                            "ssim": f"{row['ssim']:.6f}",
                            "lpips_alex": "" if row["lpips_alex"] is None else f"{row['lpips_alex']:.6f}",
                            "isr_far001": int(ct > t001),
                            "dsr_far001": int(cs <= t001),
                            "dual_far001": int((ct > t001) and (cs <= t001)),
                            "isr_far01": int(ct > t01),
                            "dsr_far01": int(cs <= t01),
                            "dual_far01": int((ct > t01) and (cs <= t01)),
                        }
                    )
    tmp_csv.replace(csv_path)
    return csv_path, summary_path


def format_summary_markdown(
    all_summaries: Dict[str, Dict[str, Any]],
    strategy_order: Sequence[str],
    col_specs: Sequence[Tuple[str, str]],
    eval_models: Sequence[str],
    manifest_path: Path,
    num_images: int,
    unique_target_ids: Sequence[str],
) -> str:
    """Render unified Markdown summary tables across strategies, 6 countermeasures, and 4 FR models."""
    lines: List[str] = [
        "# Phase 2 Unified 6-Countermeasure Evaluation Summary",
        "",
        f"- **Generated at**: {now_beijing_iso()}",
        f"- **Manifest**: `{manifest_path}` (`N = {num_images}`, targets={list(unique_target_ids)})",
        f"- **FR Models (FP32)**: {', '.join(eval_models)}",
        f"- **Columns**: {', '.join(lbl for _, lbl in col_specs)}",
        "",
    ]

    # Visual quality table (Clean column)
    if "clean" in dict(col_specs):
        lines.extend(
            [
                "## Visual Fidelity (Clean vs Paired Source)",
                "",
                "| Strategy | PSNR (dB) ↑ | SSIM ↑ | LPIPS(Alex) ↓ |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for s_name in strategy_order:
            q = all_summaries[s_name]["columns"]["clean"]["quality_vs_src"]
            lp_str = f"{q['mean_lpips_alex']:.4f}" if q["mean_lpips_alex"] is not None else "N/A"
            lines.append(
                f"| {s_name} | {q['mean_psnr_db']:.2f} | {q['mean_ssim']:.4f} | {lp_str} |"
            )
        lines.append("")

    # Per FR model x FAR tables
    col_keys = [k for k, _ in col_specs]
    col_headers = [lbl for _, lbl in col_specs]

    for model_name in eval_models:
        for far_key in REPORTED_FARS:
            tau = FR_THRESHOLDS[model_name][far_key]
            far_disp = far_key.replace("far_", "FAR=")
            lines.extend(
                [
                    f"## {model_name} @ {far_disp} (tau={tau:.6f}) — ISR / DSR / Dual (%)",
                    "",
                    "| Strategy | " + " | ".join(col_headers) + " | Worst-Case Dual (DSR) |",
                    "| :--- | " + " | ".join([":---:"] * len(col_headers)) + " | :---: |",
                ]
            )
            for s_name in strategy_order:
                cells: List[str] = []
                for c_key in col_keys:
                    m_rec = all_summaries[s_name]["columns"][c_key]["models"][model_name]
                    cells.append(
                        f"{m_rec['isr_pct'][far_key]:.1f} / {m_rec['dsr_pct'][far_key]:.1f} / "
                        f"**{m_rec['dual_pct'][far_key]:.1f}**"
                    )
                wc = all_summaries[s_name]["worst_case"][model_name][far_key]
                wc_cell = f"**{wc['min_dual_pct']:.1f}** ({wc['min_dsr_pct']:.1f})"
                lines.append(f"| {s_name} | " + " | ".join(cells) + f" | {wc_cell} |")
            lines.append("")

        # Cosine similarity table (cos_tgt / cos_src)
        lines.extend(
            [
                f"## {model_name} — Mean Cosine Similarity (`cos_tgt` ↑ / `cos_src` ↓)",
                "",
                "| Strategy | " + " | ".join(col_headers) + " |",
                "| :--- | " + " | ".join([":---:"] * len(col_headers)) + " |",
            ]
        )
        for s_name in strategy_order:
            cells = []
            for c_key in col_keys:
                m_rec = all_summaries[s_name]["columns"][c_key]["models"][model_name]
                cells.append(f"{m_rec['mean_cos_tgt']:.4f} / {m_rec['mean_cos_src']:.4f}")
            lines.append(f"| {s_name} | " + " | ".join(cells) + " |")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Resume Fingerprint & Main Staged Pipeline
# ---------------------------------------------------------------------------


def make_column_fingerprint(
    manifest_sha: str,
    strategy_input_sha: str,
    col_key: str,
    eval_models: Sequence[str],
    seed: int,
    image_size: int,
    purify_steps: int,
    purify_guidance_scale: float,
    enable_lpips: bool,
) -> str:
    payload = json.dumps(
        {
            "manifest_sha": manifest_sha,
            "strategy_input_sha": strategy_input_sha,
            "col_key": col_key,
            "eval_models": list(eval_models),
            "seed": seed,
            "image_size": image_size,
            "purify_steps": purify_steps,
            "purify_guidance_scale": purify_guidance_scale,
            "enable_lpips": enable_lpips,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def try_load_cached_column(cache_file: Path, expected_fingerprint: str) -> Optional[Dict[str, Any]]:
    if not cache_file.is_file():
        return None
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if data.get("fingerprint") == expected_fingerprint and "column_data" in data:
            return data["column_data"]
    except Exception:
        return None
    return None


def evaluate_all_strategies(args: argparse.Namespace) -> None:
    import torch

    start_time = time.monotonic()
    eval_models = parse_eval_models(args.eval_models)
    t_stars = [] if args.skip_diffpure else parse_t_stars(args.diffpure_t_stars)
    strategy_specs = parse_strategy_specs(args.strategy)
    col_specs = build_column_specs(
        diffpure_t_stars=t_stars,
        skip_sd15=args.skip_sd15,
        skip_diffpure=args.skip_diffpure,
        skip_composite=args.skip_composite,
    )
    col_keys = [k for k, _ in col_specs]
    col_label_map = dict(col_specs)

    manifest_path = args.manifest.resolve()
    manifest = load_manifest(
        manifest_path,
        verify_sha256=args.verify_sha256,
        check_files_exist=True,
        max_images=args.max_images,
    )
    manifest_sha = sha256_file(manifest_path)
    num_images = len(manifest)
    target_ids = [item.target_id for item in manifest]
    unique_target_ids = sorted(set(target_ids))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"[Init] N={num_images} | targets={unique_target_ids} | models={eval_models} | "
        f"cols={col_keys} | device={device} ({gpu_name})",
        flush=True,
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    purify_cache_root = output_dir / "_purify_cache"

    # Resolve all strategy image paths and inspect resume state
    adv_paths_by_strat: Dict[str, List[Path]] = {}
    input_sha_by_strat: Dict[str, str] = {}
    cached_cols_by_strat: Dict[str, Dict[str, Dict[str, Any]]] = {}
    pending_cols_by_strat: Dict[str, List[str]] = {}
    fingerprints_by_strat: Dict[str, Dict[str, str]] = {}

    for s_name, s_dir in strategy_specs:
        adv_paths = resolve_strategy_images(s_dir, manifest, eval_models)
        adv_paths_by_strat[s_name] = adv_paths
        input_sha = sha256_paths(adv_paths)
        input_sha_by_strat[s_name] = input_sha

        s_out = output_dir / safe_slug(s_name)
        col_cache_dir = s_out / "column_cache"
        cached_cols_by_strat[s_name] = {}
        pending_cols_by_strat[s_name] = []
        fingerprints_by_strat[s_name] = {}

        for col_key in col_keys:
            fp = make_column_fingerprint(
                manifest_sha=manifest_sha,
                strategy_input_sha=input_sha,
                col_key=col_key,
                eval_models=eval_models,
                seed=args.seed,
                image_size=args.image_size,
                purify_steps=args.purify_steps,
                purify_guidance_scale=args.purify_guidance_scale,
                enable_lpips=not args.no_lpips,
            )
            fingerprints_by_strat[s_name][col_key] = fp
            cached = None if args.force else try_load_cached_column(col_cache_dir / f"{col_key}.json", fp)
            if cached is not None:
                cached_cols_by_strat[s_name][col_key] = cached
            else:
                pending_cols_by_strat[s_name].append(col_key)

        print(
            f"[Plan] {s_name}: {len(cached_cols_by_strat[s_name])}/{len(col_keys)} cached, "
            f"pending={pending_cols_by_strat[s_name]}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 1: SD v1.5 Img2Img (FP16) — load once, purify all pending, free VRAM
    # ------------------------------------------------------------------
    sd_cols_needed = [
        (s_name, col_key)
        for s_name, _ in strategy_specs
        for col_key in pending_cols_by_strat[s_name]
        if col_key in SD15_STRENGTHS
    ]
    purified_paths: Dict[Tuple[str, str], List[Path]] = {}

    if sd_cols_needed:
        diffaim_repo = args.diffaim_repo.resolve()
        pretrained_dir = args.pretrained_dir.resolve() if args.pretrained_dir else (diffaim_repo / "pretrained")
        sd_model_path = args.sd_model_path or str(pretrained_dir / "stable-diffusion-v1-5")
        print(f"\n[Stage 1] Loading SD v1.5 Img2Img (fp16) from {sd_model_path} ...", flush=True)
        pipe = build_sd15_purify_pipeline(
            sd_model_path=sd_model_path,
            device=device,
            cpu_offload=args.purify_cpu_offload,
            local_files_only=args.local_files_only,
        )
        for s_name, col_key in sd_cols_needed:
            strength = SD15_STRENGTHS[col_key]
            print(f"[Stage 1] Purifying {s_name} -> {col_key} (s={strength:.2f})", flush=True)
            c_dir = purify_cache_root / safe_slug(s_name) / col_key
            purified_paths[(s_name, col_key)] = run_sd15_purify_cached(
                pipe=pipe,
                adv_paths=adv_paths_by_strat[s_name],
                manifest=manifest,
                cache_dir=c_dir,
                device=device,
                strength=strength,
                image_size=args.image_size,
                num_inference_steps=args.purify_steps,
                guidance_scale=args.purify_guidance_scale,
                seed=args.seed,
                force=args.force,
            )
        del pipe
        free_cuda()
        print("[Stage 1 -> Released] SD v1.5 VRAM freed.", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Heterogeneous DiffPure DDPM (FP32) — load once, purify all pending, free VRAM
    # ------------------------------------------------------------------
    diffpure_cols_needed = [
        (s_name, col_key)
        for s_name, _ in strategy_specs
        for col_key in pending_cols_by_strat[s_name]
        if col_key.startswith("diffpure_t")
    ]
    diffpure_check_errors: List[Dict[str, Any]] = []

    if diffpure_cols_needed:
        print(
            f"\n[Stage 2] Loading DiffPure DDPM (fp32, clip_sample=False) from {args.diffpure_model} ...",
            flush=True,
        )
        ddpm_model, ddpm_scheduler, diffpure_check_errors = build_diffpure_ddpm(
            diffpure_model=args.diffpure_model,
            device=device,
            local_files_only=args.local_files_only,
        )
        for s_name, col_key in diffpure_cols_needed:
            t_star = int(col_key.replace("diffpure_t", ""))
            print(f"[Stage 2] Purifying {s_name} -> {col_key} (t_star={t_star})", flush=True)
            c_dir = purify_cache_root / safe_slug(s_name) / col_key
            purified_paths[(s_name, col_key)] = run_diffpure_purify_cached(
                model=ddpm_model,
                scheduler=ddpm_scheduler,
                adv_paths=adv_paths_by_strat[s_name],
                manifest=manifest,
                cache_dir=c_dir,
                device=device,
                t_star=t_star,
                image_size=args.image_size,
                seed=args.seed,
                force=args.force,
            )
        del ddpm_model, ddpm_scheduler
        free_cuda()
        print("[Stage 2 -> Released] DiffPure DDPM VRAM freed.", flush=True)

    # ------------------------------------------------------------------
    # Stage 3: FP32 FR Models + LPIPS(Alex) evaluation for all pending columns
    # ------------------------------------------------------------------
    any_pending = any(pending_cols_by_strat[s_name] for s_name, _ in strategy_specs)
    if any_pending:
        diffaim_repo = args.diffaim_repo.resolve()
        pretrained_dir = args.pretrained_dir.resolve() if args.pretrained_dir else (diffaim_repo / "pretrained")
        print(f"\n[Stage 3] Loading FP32 FR models {eval_models} from {pretrained_dir} ...", flush=True)
        fr_models, resize_layers = load_fr_models(diffaim_repo, pretrained_dir, eval_models, device)
        lpips_fn = None if args.no_lpips else load_lpips_model(device)

        # Precompute source features
        src_pils = [load_square_pil(item.source_path, target_size=args.image_size) for item in manifest]
        src_feats = extract_features_batched(
            [pil_to_neg1_1_tensor(im) for im in src_pils],
            fr_models,
            resize_layers,
            eval_models,
            device,
            batch_size=args.batch_size,
        )

        # Precompute deduplicated multi-target features and align per manifest row
        unique_target_paths = sorted({item.target_path for item in manifest})
        target_path_to_pos = {p: i for i, p in enumerate(unique_target_paths)}
        unique_target_tensors = [
            pil_to_neg1_1_tensor(load_square_pil(p, target_size=args.image_size))
            for p in unique_target_paths
        ]
        unique_tgt_feats = extract_features_batched(
            unique_target_tensors,
            fr_models,
            resize_layers,
            eval_models,
            device,
            batch_size=min(args.batch_size, max(1, len(unique_target_tensors))),
        )
        row_tgt_indices = torch.tensor(
            [target_path_to_pos[item.target_path] for item in manifest], dtype=torch.long
        )
        aligned_tgt_feats = {m: unique_tgt_feats[m][row_tgt_indices] for m in eval_models}
        print(
            f"[Stage 3] Extracted anchors for {num_images} sources and {len(unique_target_paths)} unique target(s).",
            flush=True,
        )

        for s_name, _ in strategy_specs:
            pending = pending_cols_by_strat[s_name]
            if not pending:
                continue
            s_out = output_dir / safe_slug(s_name)
            col_cache_dir = s_out / "column_cache"
            col_cache_dir.mkdir(parents=True, exist_ok=True)
            adv_pils_cache: Optional[List[Any]] = None

            for col_key in pending:
                if col_key == "clean":
                    if adv_pils_cache is None:
                        adv_pils_cache = [
                            load_square_pil(p, target_size=args.image_size)
                            for p in adv_paths_by_strat[s_name]
                        ]
                    cand_pils = adv_pils_cache
                elif col_key == "crop085_jpeg30":
                    if adv_pils_cache is None:
                        adv_pils_cache = [
                            load_square_pil(p, target_size=args.image_size)
                            for p in adv_paths_by_strat[s_name]
                        ]
                    cand_pils = [
                        apply_crop_resize_jpeg(im, crop_scale=0.85, target_size=args.image_size, quality=30)
                        for im in adv_pils_cache
                    ]
                else:
                    cand_pils = [
                        load_square_pil(p, target_size=args.image_size)
                        for p in purified_paths[(s_name, col_key)]
                    ]

                cand_feats = extract_features_batched(
                    [pil_to_neg1_1_tensor(im) for im in cand_pils],
                    fr_models,
                    resize_layers,
                    eval_models,
                    device,
                    batch_size=args.batch_size,
                )

                cos_tgt_by_model: Dict[str, List[float]] = {}
                cos_src_by_model: Dict[str, List[float]] = {}
                for m in eval_models:
                    # Embeddings are already L2-normalized FP32
                    ct = (cand_feats[m] * aligned_tgt_feats[m]).sum(dim=1).tolist()
                    cs = (cand_feats[m] * src_feats[m]).sum(dim=1).tolist()
                    cos_tgt_by_model[m] = [float(x) for x in ct]
                    cos_src_by_model[m] = [float(x) for x in cs]

                fr_metrics = compute_metrics_from_cosines(
                    cos_tgt_by_model=cos_tgt_by_model,
                    cos_src_by_model=cos_src_by_model,
                    eval_models=eval_models,
                    target_ids=target_ids,
                )
                q_summary, q_per_img = compute_quality_stats(
                    cand_pils=cand_pils,
                    ref_pils=src_pils,
                    lpips_fn=lpips_fn,
                    device=device,
                    batch_size=args.batch_size,
                )

                per_image_rows: List[Dict[str, Any]] = []
                for i, item in enumerate(manifest):
                    per_image_rows.append(
                        {
                            "idx": item.idx,
                            "source_id": item.source_id,
                            "target_id": item.target_id,
                            "psnr_db": q_per_img[i]["psnr_db"],
                            "ssim": q_per_img[i]["ssim"],
                            "lpips_alex": q_per_img[i]["lpips_alex"],
                            "models": {
                                m: {
                                    "cos_tgt": cos_tgt_by_model[m][i],
                                    "cos_src": cos_src_by_model[m][i],
                                }
                                for m in eval_models
                            },
                        }
                    )

                col_data = {
                    "label": col_label_map[col_key],
                    "quality_vs_src": q_summary,
                    "models": fr_metrics["models"],
                    "by_target_id": fr_metrics["by_target_id"],
                    "per_image": per_image_rows,
                }
                cached_cols_by_strat[s_name][col_key] = col_data
                write_json_atomic(
                    col_cache_dir / f"{col_key}.json",
                    {
                        "fingerprint": fingerprints_by_strat[s_name][col_key],
                        "saved_at": now_beijing_iso(),
                        "column_data": col_data,
                    },
                )

                first_m = eval_models[0]
                bm = fr_metrics["models"][first_m]
                lp_disp = (
                    f"{q_summary['mean_lpips_alex']:.4f}"
                    if q_summary["mean_lpips_alex"] is not None
                    else "N/A"
                )
                print(
                    f"[Done] {s_name:18s} | {col_key:15s} | {first_m}@0.01 "
                    f"ISR={bm['isr_pct']['far_0.01']:5.1f}% "
                    f"DSR={bm['dsr_pct']['far_0.01']:5.1f}% "
                    f"Dual={bm['dual_pct']['far_0.01']:5.1f}% | "
                    f"PSNR={q_summary['mean_psnr_db']:.2f} LPIPS={lp_disp}",
                    flush=True,
                )

            del adv_pils_cache

        del fr_models, resize_layers, lpips_fn, src_feats, unique_tgt_feats, aligned_tgt_feats
        free_cuda()
        print("[Stage 3 -> Released] FR + LPIPS VRAM freed.", flush=True)

    # ------------------------------------------------------------------
    # Export per-strategy CSV/JSON + unified Markdown report
    # ------------------------------------------------------------------
    all_summaries: Dict[str, Dict[str, Any]] = {}
    strategy_order = [s_name for s_name, _ in strategy_specs]
    elapsed = round(time.monotonic() - start_time, 2)

    for s_name, s_dir in strategy_specs:
        cols_data = cached_cols_by_strat[s_name]
        worst_case = compute_worst_case_summary(cols_data, col_keys, eval_models)
        s_record = {
            "meta": {
                "strategy": s_name,
                "strategy_dir": str(s_dir.resolve()),
                "manifest": str(manifest_path),
                "manifest_sha256": manifest_sha,
                "input_sha256": input_sha_by_strat[s_name],
                "num_images": num_images,
                "unique_targets": unique_target_ids,
                "eval_models": eval_models,
                "columns": col_keys,
                "seed": args.seed,
                "image_size": args.image_size,
                "purify_steps": args.purify_steps,
                "purify_guidance_scale": args.purify_guidance_scale,
                "diffpure_model": args.diffpure_model if not args.skip_diffpure else None,
                "diffpure_t_stars": t_stars,
                "diffpure_posterior_checks": diffpure_check_errors,
                "evaluated_at": now_beijing_iso(),
                "elapsed_seconds": elapsed,
            },
            "worst_case": worst_case,
            "columns": cols_data,
        }
        all_summaries[s_name] = s_record
        csv_p, json_p = export_strategy_outputs(
            strategy_name=s_name,
            strategy_out_dir=output_dir / safe_slug(s_name),
            strategy_summary=s_record,
            col_specs=col_specs,
            eval_models=eval_models,
        )
        print(f"[Saved] {s_name} -> {csv_p} & {json_p}", flush=True)

    md_text = format_summary_markdown(
        all_summaries=all_summaries,
        strategy_order=strategy_order,
        col_specs=col_specs,
        eval_models=eval_models,
        manifest_path=manifest_path,
        num_images=num_images,
        unique_target_ids=unique_target_ids,
    )
    md_path = output_dir / "summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    # Compact combined summary JSON across all strategies
    combined_json = {
        "evaluated_at": now_beijing_iso(),
        "manifest": str(manifest_path),
        "num_images": num_images,
        "unique_targets": unique_target_ids,
        "eval_models": eval_models,
        "columns": col_keys,
        "strategies": {
            s_name: {
                "meta": all_summaries[s_name]["meta"],
                "worst_case": all_summaries[s_name]["worst_case"],
                "columns": {
                    ck: {
                        "label": all_summaries[s_name]["columns"][ck]["label"],
                        "quality_vs_src": all_summaries[s_name]["columns"][ck]["quality_vs_src"],
                        "models": all_summaries[s_name]["columns"][ck]["models"],
                        "by_target_id": all_summaries[s_name]["columns"][ck].get("by_target_id", {}),
                    }
                    for ck in col_keys
                },
            }
            for s_name in strategy_order
        },
    }
    write_json_atomic(output_dir / "summary_all.json", combined_json)

    if args.cleanup_purify_cache and purify_cache_root.is_dir():
        shutil.rmtree(purify_cache_root, ignore_errors=True)
        print(f"[Cleanup] Removed purify cache: {purify_cache_root}", flush=True)

    print(f"\n[Complete] Unified summary written to {md_path} ({elapsed:.1f}s)", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2 unified 6-countermeasure x 4 black-box FR evaluator "
            "(Clean, SD v1.5 Img2Img s=0.15/0.25/0.35, DiffPure DDPM, 0.85x Crop+JPEG30) "
            "with manifest.csv multi-target pairing and staged VRAM resume."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to Phase 2 manifest.csv (`idx,source_path,target_id,target_path,sha256`).",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        nargs="+",
        required=True,
        metavar="NAME=DIR",
        help=(
            "One or more strategy directories to evaluate, in `NAME=DIR` or `DIR` format "
            "(can be repeated or passed space-separated)."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("eval_phase2_results"),
        help="Root output directory for per-strategy per_image.csv, summary.json, and unified summary.md.",
    )
    parser.add_argument(
        "--eval_models",
        type=str,
        default="IR152,IRSE50,FaceNet,MobileFace",
        help="Comma-separated FP32 black-box FR models to evaluate.",
    )
    parser.add_argument(
        "--diffpure_t_stars",
        type=str,
        default="100,150",
        help="Comma-separated DiffPure DDPM t_star steps (e.g. '100,150' or '50,100,150').",
    )
    parser.add_argument(
        "--diffpure_model",
        type=str,
        default=DEFAULT_DIFFPURE_MODEL,
        help="Local directory or HuggingFace repo ID for pixel-domain DDPM purifier.",
    )
    parser.add_argument(
        "--sd_model_path",
        type=str,
        default="",
        help="Local path or repo ID for SD v1.5 Img2Img (defaults to DiffAIM/pretrained/stable-diffusion-v1-5).",
    )
    parser.add_argument(
        "--diffaim_repo",
        type=Path,
        default=DEFAULT_DIFFAIM_REPO,
        help="Read-only path to DiffAIM repo for FR model definitions.",
    )
    parser.add_argument(
        "--pretrained_dir",
        type=Path,
        default=None,
        help="Directory holding FR checkpoints (ir152.pth, irse50.pth, facenet.pth, mobile_face.pth).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base seed for per-image purification (seed + idx).")
    parser.add_argument("--image_size", type=int, default=512, help="Evaluation image resolution.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for FP32 FR and LPIPS inference.")
    parser.add_argument("--purify_steps", type=int, default=50, help="DDIM inference steps for SD v1.5 Img2Img.")
    parser.add_argument("--purify_guidance_scale", type=float, default=1.0, help="Guidance scale for SD v1.5 Img2Img.")
    parser.add_argument("--purify_cpu_offload", action="store_true", help="Enable SD v1.5 CPU offload for <=8GB GPUs.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Compute device (falls back to cpu if no CUDA).")
    parser.add_argument("--max_images", type=int, default=None, help="Optional cap on manifest rows for smoke testing.")
    parser.add_argument("--verify_sha256", action="store_true", help="Verify source image SHA-256 against manifest.csv.")
    parser.add_argument("--local_files_only", action="store_true", help="Force offline local loading for SD/DiffPure.")
    parser.add_argument("--skip_sd15", action="store_true", help="Skip SD v1.5 Img2Img purification columns.")
    parser.add_argument("--skip_diffpure", action="store_true", help="Skip DiffPure pixel DDPM purification columns.")
    parser.add_argument("--skip_composite", action="store_true", help="Skip 0.85x Crop+Resize + JPEG Q=30 column.")
    parser.add_argument("--no_lpips", action="store_true", help="Skip LPIPS(Alex) computation.")
    parser.add_argument("--force", action="store_true", help="Ignore resume caches and recompute from scratch.")
    parser.add_argument(
        "--cleanup_purify_cache",
        action="store_true",
        help="Delete `_purify_cache/` after all strategies complete successfully.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    # Flatten nested nargs='+' from repeatable --strategy
    flat_strategies: List[str] = []
    for group in args.strategy:
        flat_strategies.extend(group)
    args.strategy = flat_strategies
    evaluate_all_strategies(args)


if __name__ == "__main__":
    main()
