#!/usr/bin/env python3
"""Phase 2 independent dataset preparation script (CelebA-HQ N=100 + FFHQ streaming).

Features:
1. CelebA-HQ independent main set (N=100, strict anti-leakage):
   - Recursively scans `--celeba_dir` while excluding `--target_dir` and hidden/metadata files.
   - Strictly excludes all 76 Phase-0/Phase-1 development samples (`00000`–`00075` by ID/filename).
   - Deterministically samples N images with `--seed` (default 42), center-crops & resizes to
     512x512 RGB PNG under `data_phase2/celebahq_100/source/`.
   - Balances multi-target pairing (e.g., 4 AMT-GAN targets -> 25 sources per target) and writes
     `manifest.csv` (`idx,source_path,target_id,target_path,sha256`).
2. FFHQ cross-dataset generalization set (streaming=True, zero full-dataset download):
   - Streams only the first `--ffhq_num` (e.g. 50 or 100) faces from HuggingFace `datasets`
     with `streaming=True` (compatible with `HF_ENDPOINT=https://hf-mirror.com`).
   - Resizes & saves as 512x512 RGB PNG under `data_phase2/ffhq_100/source/` and writes
     paired `manifest.csv`.
3. Supports independent `--only_celeba` / `--only_ffhq` execution.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

sys.dont_write_bytecode = True

IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif")
MANIFEST_FIELDS: Tuple[str, ...] = ("idx", "source_path", "target_id", "target_path", "sha256")
DEFAULT_EXCLUDE_MIN = 0
DEFAULT_EXCLUDE_MAX = 75
DEFAULT_FFHQ_REPOS: Tuple[str, ...] = (
    "marcosv/ffhq-dataset",
    "gaunernst/ffhq-1024-wds",
    "RichardErkhov/FFHQ512",
    "Ryan-sjtu/ffhq512-caption",
)
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_FALLBACK_TARGET_DIR = REPO_ROOT / "DiffAIM" / "dataset_celeba100" / "target"

# Precompiled pattern matching a standalone 5-digit excluded ID 00000..00075
_FIVE_DIGIT_EXCLUDED_RE = re.compile(r"(?<!\d)000(?:[0-6]\d|7[0-5])(?!\d)")
_DIGIT_GROUP_RE = re.compile(r"\d+")


def now_beijing_iso() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_posix_relpath(path: Path, base: Path) -> str:
    """Return a portable POSIX path relative to `base` when possible."""
    resolved_path = path.resolve()
    resolved_base = base.resolve()
    try:
        return resolved_path.relative_to(resolved_base).as_posix()
    except ValueError:
        return resolved_path.as_posix()


def extract_numeric_id(path_or_name: Union[str, Path]) -> Optional[int]:
    """Extract the canonical integer ID from an image filename/stem when unambiguous.

    Examples:
        '00000.jpg'       -> 0
        '00075.png'       -> 75
        '75.jpg'          -> 75
        '00076.jpg'       -> 76
        'celeba_00042.png'-> 42
        '00012_align.png' -> 12
        'face1_00100.png' -> 100 (trailing/last primary numeric ID)
    """
    stem = Path(str(path_or_name)).stem.strip()
    if not stem:
        return None
    if stem.isdigit():
        return int(stem)

    groups = _DIGIT_GROUP_RE.findall(stem)
    if not groups:
        return None
    if len(groups) == 1:
        return int(groups[0])

    # If multiple digit groups exist (e.g. 'batch1_00076' or '00042_v2'),
    # prefer a 5+ digit CelebA-HQ style ID token if present; otherwise take the longest token.
    five_plus = [g for g in groups if len(g) >= 5]
    if five_plus:
        return int(five_plus[-1])
    longest = max(groups, key=len)
    return int(longest)


def is_excluded_celeba_sample(
    path_or_name: Union[str, Path],
    exclude_min: int = DEFAULT_EXCLUDE_MIN,
    exclude_max: int = DEFAULT_EXCLUDE_MAX,
    extra_excluded_stems: Optional[Set[str]] = None,
) -> bool:
    """Return True if a CelebA-HQ image belongs to the forbidden Phase-0/1 range (`00000`–`00075`).

    Applies strict multi-rule matching:
    1. Exact stem match against canonical 5-digit stems (`00000`..`00075`), unpadded stems
       (`0`..`75`), or user-provided `extra_excluded_stems`.
    2. Standalone 5-digit token `00000`..`00075` anywhere in stem (only when default 0..75 range
       covers it).
    3. Extracted numeric ID in `[exclude_min, exclude_max]` inclusive.
    """
    stem = Path(str(path_or_name)).stem.strip()
    if not stem:
        return True

    if extra_excluded_stems and stem in extra_excluded_stems:
        return True

    # Rule 1: exact stem match for any integer in [exclude_min, exclude_max]
    if stem.isdigit():
        num = int(stem)
        return exclude_min <= num <= exclude_max

    # Rule 2: explicit 5-digit token check when default leakage range [0, 75] applies
    if exclude_min <= 0 and exclude_max >= 75 and _FIVE_DIGIT_EXCLUDED_RE.search(stem):
        return True

    # Rule 3: parsed numeric ID in excluded range
    num_id = extract_numeric_id(stem)
    if num_id is not None and exclude_min <= num_id <= exclude_max:
        return True

    return False


def _is_hidden_or_system_path(path: Path, root: Path) -> bool:
    """Skip macOS resource forks (`._*`), `__MACOSX`, and dot-hidden files/dirs."""
    try:
        rel_parts = path.resolve().relative_to(root.resolve()).parts
    except ValueError:
        rel_parts = path.parts
    for part in rel_parts:
        if part.startswith(".") or part == "__MACOSX":
            return True
    return False


def discover_images(
    directory: Path,
    recursive: bool = True,
    exclude_dirs: Optional[Sequence[Path]] = None,
) -> List[Path]:
    """Discover all valid image files inside `directory` in deterministic sorted order."""
    root = directory.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")

    excluded_resolved = [d.resolve() for d in (exclude_dirs or []) if d is not None]

    def _under_excluded(p: Path) -> bool:
        rp = p.resolve()
        for ex in excluded_resolved:
            if rp == ex or ex in rp.parents:
                return True
        return False

    iterator: Iterable[Path] = root.rglob("*") if recursive else root.iterdir()
    found: List[Path] = []
    for p in iterator:
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if _is_hidden_or_system_path(p, root):
            continue
        if _under_excluded(p):
            continue
        found.append(p.resolve())

    # Sort deterministically by POSIX relative path
    found.sort(key=lambda x: x.relative_to(root).as_posix())
    return found


def filter_and_sample_celeba(
    candidate_paths: Sequence[Path],
    num_samples: int,
    seed: int = 42,
    exclude_min: int = DEFAULT_EXCLUDE_MIN,
    exclude_max: int = DEFAULT_EXCLUDE_MAX,
    extra_excluded_stems: Optional[Set[str]] = None,
) -> Tuple[List[Path], List[Path]]:
    """Strictly exclude `exclude_min`..`exclude_max` (00000–00075) and deterministically sample `num_samples`.

    Returns:
        (selected_paths, excluded_paths)
        `selected_paths` are returned in deterministic sorted order after sampling so indices are clean.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    eligible: List[Path] = []
    excluded: List[Path] = []
    for p in candidate_paths:
        if is_excluded_celeba_sample(
            p,
            exclude_min=exclude_min,
            exclude_max=exclude_max,
            extra_excluded_stems=extra_excluded_stems,
        ):
            excluded.append(p)
        else:
            eligible.append(p)

    # Sort eligible pool deterministically before RNG sampling
    eligible.sort(key=lambda x: (x.name, x.as_posix()))

    if len(eligible) < num_samples:
        raise ValueError(
            f"Insufficient CelebA-HQ source images after excluding {exclude_min:05d}–{exclude_max:05d}: "
            f"need {num_samples}, found {len(eligible)} eligible ({len(excluded)} excluded)."
        )

    rng = random.Random(seed)
    sampled = rng.sample(eligible, k=num_samples)
    sampled.sort(key=lambda x: (x.stem, x.as_posix()))

    # Double-check invariant: zero leakage
    for p in sampled:
        if is_excluded_celeba_sample(
            p,
            exclude_min=exclude_min,
            exclude_max=exclude_max,
            extra_excluded_stems=extra_excluded_stems,
        ):
            raise AssertionError(f"Leakage guard triggered on sampled file: {p}")

    return sampled, excluded


def assign_balanced_targets(
    num_sources: int,
    targets: Sequence[Tuple[str, str]],
    pairing_mode: str = "block",
) -> List[Tuple[str, str]]:
    """Assign targets evenly across `num_sources` items.

    Args:
        num_sources: Total number of source images (e.g., 100).
        targets: Sequence of `(target_id, target_path)` tuples (e.g., 4 AMT-GAN targets).
                 If empty, returns `("", "")` for every source.
        pairing_mode:
            - `"block"` (default): Contiguous balanced blocks (for N=100, K=4:
              0–24 -> T0, 25–49 -> T1, 50–74 -> T2, 75–99 -> T3).
            - `"round_robin"`: Interleaved `idx % K`.

    Returns:
        List of length `num_sources` of `(target_id, target_path)` pairs.
    """
    if num_sources < 0:
        raise ValueError(f"num_sources must be >= 0, got {num_sources}")
    if num_sources == 0:
        return []
    if not targets:
        return [("", "") for _ in range(num_sources)]

    k = len(targets)
    if pairing_mode == "block":
        base = num_sources // k
        rem = num_sources % k
        assigned: List[Tuple[str, str]] = []
        for t_idx, target_pair in enumerate(targets):
            count = base + (1 if t_idx < rem else 0)
            assigned.extend([target_pair] * count)
        assert len(assigned) == num_sources
        return assigned
    if pairing_mode == "round_robin":
        return [targets[i % k] for i in range(num_sources)]
    raise ValueError(f"Unsupported pairing_mode: {pairing_mode!r}. Expected 'block' or 'round_robin'.")


def write_manifest_csv(manifest_path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Atomically write `manifest.csv` with exact Phase 2 schema."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MANIFEST_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in MANIFEST_FIELDS})
    tmp_path.replace(manifest_path)


def _center_crop_and_resize_pil(img: Any, image_size: int) -> Any:
    """Convert to RGB, center-crop to square if needed, and resize to (image_size, image_size)."""
    from PIL import Image

    rgb = img.convert("RGB")
    w, h = rgb.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        rgb = rgb.crop((left, top, left + side, top + side))
    if rgb.size != (image_size, image_size):
        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
        rgb = rgb.resize((image_size, image_size), resample=resample)
    return rgb


def save_resized_png(src_or_pil: Union[Path, Any], dst_path: Path, image_size: int = 512) -> str:
    """Resize an image (file path or PIL Image) to `image_size`x`image_size` RGB PNG and return sha256."""
    from PIL import Image

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(src_or_pil, Path):
        with Image.open(src_or_pil) as im:
            out = _center_crop_and_resize_pil(im, image_size)
    else:
        out = _center_crop_and_resize_pil(src_or_pil, image_size)

    tmp_path = dst_path.with_suffix(".png.tmp")
    out.save(tmp_path, format="PNG")
    tmp_path.replace(dst_path)
    return sha256_file(dst_path)


def prepare_target_pool(
    target_dir: Optional[Path],
    dest_target_dir: Path,
    image_size: int,
    rel_base: Path,
    allow_fallback_default: bool = True,
) -> List[Tuple[str, str]]:
    """Discover, normalize (512x512 PNG), and return `(target_id, target_path)` list."""
    chosen_dir: Optional[Path] = None
    if target_dir is not None:
        chosen_dir = target_dir.resolve()
        if not chosen_dir.is_dir():
            raise FileNotFoundError(f"--target_dir does not exist: {chosen_dir}")
    elif allow_fallback_default and DEFAULT_FALLBACK_TARGET_DIR.is_dir():
        chosen_dir = DEFAULT_FALLBACK_TARGET_DIR.resolve()
        print(
            f"[INFO] --target_dir not provided; falling back to default target dir: {chosen_dir}",
            flush=True,
        )

    if chosen_dir is None:
        print(
            "[WARN] No target images available (--target_dir omitted and default target dir missing). "
            "Manifest target_id/target_path will be empty until re-run with --target_dir.",
            flush=True,
        )
        return []

    raw_targets = discover_images(chosen_dir, recursive=False)
    if not raw_targets:
        # Try recursive if target_dir has nested layout
        raw_targets = discover_images(chosen_dir, recursive=True)
    if not raw_targets:
        raise FileNotFoundError(f"No valid target images found in {chosen_dir}")

    dest_target_dir.mkdir(parents=True, exist_ok=True)
    used_ids: Set[str] = set()
    target_pairs: List[Tuple[str, str]] = []
    for idx, t_path in enumerate(raw_targets):
        base_id = t_path.stem
        target_id = base_id if base_id not in used_ids else f"{base_id}_{idx:02d}"
        used_ids.add(target_id)
        out_path = dest_target_dir / f"{target_id}.png"
        save_resized_png(t_path, out_path, image_size=image_size)
        target_pairs.append((target_id, to_posix_relpath(out_path, rel_base)))

    print(
        f"[Targets] Prepared {len(target_pairs)} target image(s) -> {dest_target_dir}: "
        f"{[t[0] for t in target_pairs]}",
        flush=True,
    )
    return target_pairs


def prepare_celeba_dataset(
    celeba_dir: Path,
    out_dir: Path,
    target_dir: Optional[Path],
    num_samples: int = 100,
    seed: int = 42,
    image_size: int = 512,
    exclude_min: int = DEFAULT_EXCLUDE_MIN,
    exclude_max: int = DEFAULT_EXCLUDE_MAX,
    pairing_mode: str = "block",
    rel_base: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build the leak-free CelebA-HQ Phase 2 main set and write `manifest.csv`."""
    rel_root = (rel_base or Path.cwd()).resolve()
    out_dir = out_dir.resolve()
    source_out_dir = out_dir / "source"
    target_out_dir = out_dir / "target"

    exclude_dirs = [target_dir] if target_dir is not None else []
    candidates = discover_images(celeba_dir, recursive=True, exclude_dirs=exclude_dirs)
    if not candidates:
        raise FileNotFoundError(f"No image files found under --celeba_dir: {celeba_dir}")

    selected, excluded = filter_and_sample_celeba(
        candidate_paths=candidates,
        num_samples=num_samples,
        seed=seed,
        exclude_min=exclude_min,
        exclude_max=exclude_max,
    )
    print(
        f"[CelebA-HQ] Scanned {len(candidates)} images | Excluded {len(excluded)} "
        f"(range {exclude_min:05d}–{exclude_max:05d}) | Sampled {len(selected)} (seed={seed})",
        flush=True,
    )

    targets = prepare_target_pool(
        target_dir=target_dir,
        dest_target_dir=target_out_dir,
        image_size=image_size,
        rel_base=rel_root,
    )
    assigned_targets = assign_balanced_targets(len(selected), targets, pairing_mode=pairing_mode)

    source_out_dir.mkdir(parents=True, exist_ok=True)
    used_stems: Set[str] = set()
    rows: List[Dict[str, Any]] = []
    for idx, (src_path, (target_id, target_rel_path)) in enumerate(zip(selected, assigned_targets)):
        stem = src_path.stem
        out_name = f"{stem}.png" if stem not in used_stems else f"{idx:05d}_{stem}.png"
        used_stems.add(stem)
        dst_path = source_out_dir / out_name
        digest = save_resized_png(src_path, dst_path, image_size=image_size)
        rows.append(
            {
                "idx": idx,
                "source_path": to_posix_relpath(dst_path, rel_root),
                "target_id": target_id,
                "target_path": target_rel_path,
                "sha256": digest,
            }
        )

    manifest_path = out_dir / "manifest.csv"
    write_manifest_csv(manifest_path, rows)

    target_counts: Dict[str, int] = {}
    for r in rows:
        tid = r["target_id"] or "<none>"
        target_counts[tid] = target_counts.get(tid, 0) + 1

    meta = {
        "dataset": "celebahq",
        "created_at": now_beijing_iso(),
        "celeba_dir": str(celeba_dir.resolve()),
        "target_dir": str(target_dir.resolve()) if target_dir is not None else None,
        "num_samples": len(rows),
        "image_size": image_size,
        "seed": seed,
        "exclude_range": [exclude_min, exclude_max],
        "excluded_count": len(excluded),
        "pairing_mode": pairing_mode,
        "target_counts": target_counts,
        "manifest_path": to_posix_relpath(manifest_path, rel_root),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[CelebA-HQ] Done -> {manifest_path} ({len(rows)} rows, target_counts={target_counts})",
        flush=True,
    )
    return meta


def _extract_pil_from_hf_sample(sample: Dict[str, Any]) -> Any:
    """Extract a PIL Image from a streamed HuggingFace dataset item."""
    from PIL import Image

    candidate_keys = ("image", "img", "png", "jpg", "jpeg", "webp", "face")
    for key in candidate_keys:
        if key in sample and sample[key] is not None:
            val = sample[key]
            if isinstance(val, Image.Image):
                return val
            if isinstance(val, (bytes, bytearray)):
                return Image.open(io.BytesIO(val))
            if isinstance(val, dict) and val.get("bytes") is not None:
                return Image.open(io.BytesIO(val["bytes"]))

    for val in sample.values():
        if isinstance(val, Image.Image):
            return val
    raise KeyError(f"Could not locate an image field in streamed sample keys: {list(sample.keys())}")


def prepare_ffhq_dataset(
    out_dir: Path,
    target_dir: Optional[Path],
    ffhq_num: int = 100,
    image_size: int = 512,
    ffhq_repo: Optional[str] = None,
    ffhq_split: str = "train",
    hf_endpoint: Optional[str] = None,
    pairing_mode: str = "block",
    rel_base: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stream the first `ffhq_num` FFHQ faces using HuggingFace `datasets` (`streaming=True`)."""
    if ffhq_num < 1:
        raise ValueError(f"--ffhq_num must be >= 1, got {ffhq_num}")

    # Configure HF endpoint BEFORE importing datasets/huggingface_hub so mirror takes effect.
    if hf_endpoint is not None:
        if hf_endpoint.strip():
            os.environ["HF_ENDPOINT"] = hf_endpoint.strip()
        else:
            os.environ.pop("HF_ENDPOINT", None)
    elif "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    # Never force offline mode when streaming FFHQ
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("HF_DATASETS_OFFLINE", None)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for FFHQ streaming. "
            "Install it with: pip install datasets pillow"
        ) from exc

    rel_root = (rel_base or Path.cwd()).resolve()
    out_dir = out_dir.resolve()
    source_out_dir = out_dir / "source"
    target_out_dir = out_dir / "target"

    repos_to_try: List[str] = [ffhq_repo] if ffhq_repo else list(DEFAULT_FFHQ_REPOS)
    ds = None
    active_repo = ""
    last_error: Optional[Exception] = None

    print(
        f"[FFHQ] Streaming first {ffhq_num} images (HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'default')})",
        flush=True,
    )
    for repo in repos_to_try:
        try:
            print(f"[FFHQ] Trying streaming repo: {repo} (split={ffhq_split}) ...", flush=True)
            ds = load_dataset(repo, split=ffhq_split, streaming=True)
            active_repo = repo
            break
        except Exception as exc:
            last_error = exc
            print(f"[FFHQ] Repo {repo} failed: {exc}", flush=True)

    if ds is None:
        raise RuntimeError(
            f"Failed to stream FFHQ from candidate repos {repos_to_try}. Last error: {last_error}"
        )

    targets = prepare_target_pool(
        target_dir=target_dir,
        dest_target_dir=target_out_dir,
        image_size=image_size,
        rel_base=rel_root,
    )
    assigned_targets = assign_balanced_targets(ffhq_num, targets, pairing_mode=pairing_mode)

    source_out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for sample in ds:
        if idx >= ffhq_num:
            break
        pil_img = _extract_pil_from_hf_sample(sample)
        dst_path = source_out_dir / f"ffhq_{idx:05d}.png"
        digest = save_resized_png(pil_img, dst_path, image_size=image_size)
        target_id, target_rel_path = assigned_targets[idx]
        rows.append(
            {
                "idx": idx,
                "source_path": to_posix_relpath(dst_path, rel_root),
                "target_id": target_id,
                "target_path": target_rel_path,
                "sha256": digest,
            }
        )
        idx += 1
        if idx % 10 == 0 or idx == ffhq_num:
            print(f"[FFHQ] Streamed & saved {idx}/{ffhq_num}", flush=True)

    if len(rows) < ffhq_num:
        raise RuntimeError(
            f"Streamed dataset {active_repo} ended early: got {len(rows)} < requested {ffhq_num}."
        )

    manifest_path = out_dir / "manifest.csv"
    write_manifest_csv(manifest_path, rows)

    target_counts: Dict[str, int] = {}
    for r in rows:
        tid = r["target_id"] or "<none>"
        target_counts[tid] = target_counts.get(tid, 0) + 1

    meta = {
        "dataset": "ffhq",
        "created_at": now_beijing_iso(),
        "ffhq_repo": active_repo,
        "ffhq_split": ffhq_split,
        "hf_endpoint": os.environ.get("HF_ENDPOINT", ""),
        "target_dir": str(target_dir.resolve()) if target_dir is not None else None,
        "num_samples": len(rows),
        "image_size": image_size,
        "pairing_mode": pairing_mode,
        "target_counts": target_counts,
        "manifest_path": to_posix_relpath(manifest_path, rel_root),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[FFHQ] Done -> {manifest_path} ({len(rows)} rows, repo={active_repo}, target_counts={target_counts})",
        flush=True,
    )
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare Phase 2 independent evaluation datasets: "
            "(1) leak-free CelebA-HQ N=100 excluding 00000–00075; "
            "(2) streaming FFHQ cross-dataset generalization set (no 90GB download)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--only_celeba",
        action="store_true",
        help="Run only the CelebA-HQ independent split.",
    )
    mode_group.add_argument(
        "--only_ffhq",
        action="store_true",
        help="Run only the FFHQ streaming fetch.",
    )

    # CelebA-HQ options
    parser.add_argument(
        "--celeba_dir",
        type=Path,
        default=None,
        help="Source directory for CelebA-HQ images (e.g. extracted AMT-GAN assets/ or local CelebA-HQ).",
    )
    parser.add_argument(
        "--celeba_num",
        type=int,
        default=100,
        help="Number of independent CelebA-HQ source images to sample after excluding 00000–00075.",
    )
    parser.add_argument(
        "--celeba_out",
        type=Path,
        default=Path("data_phase2/celebahq_100"),
        help="Output directory for CelebA-HQ source PNGs, targets, and manifest.csv.",
    )
    parser.add_argument(
        "--exclude_min",
        type=int,
        default=DEFAULT_EXCLUDE_MIN,
        help="Inclusive minimum numeric ID to exclude for leakage prevention.",
    )
    parser.add_argument(
        "--exclude_max",
        type=int,
        default=DEFAULT_EXCLUDE_MAX,
        help="Inclusive maximum numeric ID to exclude for leakage prevention (default 75 -> 00000–00075).",
    )

    # Shared target & formatting options
    parser.add_argument(
        "--target_dir",
        type=Path,
        default=None,
        help="Directory containing target identity images (e.g. 4 standard AMT-GAN targets for 25x4 balanced pairing).",
    )
    parser.add_argument(
        "--pairing_mode",
        type=str,
        default="block",
        choices=["block", "round_robin"],
        help="Balanced multi-target pairing layout across sources.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for deterministic CelebA-HQ sampling.",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=512,
        help="Target square PNG resolution (512x512).",
    )

    # FFHQ streaming options
    parser.add_argument(
        "--ffhq_num",
        type=int,
        default=100,
        help="Number of FFHQ images to stream (e.g. 50 or 100).",
    )
    parser.add_argument(
        "--ffhq_out",
        type=Path,
        default=Path("data_phase2/ffhq_100"),
        help="Output directory for FFHQ source PNGs, targets, and manifest.csv.",
    )
    parser.add_argument(
        "--ffhq_repo",
        type=str,
        default=None,
        help=(
            "Explicit HuggingFace dataset repo ID for FFHQ streaming "
            f"(default tries: {', '.join(DEFAULT_FFHQ_REPOS)})."
        ),
    )
    parser.add_argument(
        "--ffhq_split",
        type=str,
        default="train",
        help="HuggingFace dataset split name for FFHQ streaming.",
    )
    parser.add_argument(
        "--hf_endpoint",
        type=str,
        default=None,
        help="Override HF_ENDPOINT (defaults to existing env var or https://hf-mirror.com).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    run_celeba = not args.only_ffhq
    run_ffhq = not args.only_celeba

    if run_celeba:
        if args.celeba_dir is None:
            parser.error("--celeba_dir is required unless --only_ffhq is specified.")
        prepare_celeba_dataset(
            celeba_dir=args.celeba_dir,
            out_dir=args.celeba_out,
            target_dir=args.target_dir,
            num_samples=args.celeba_num,
            seed=args.seed,
            image_size=args.image_size,
            exclude_min=args.exclude_min,
            exclude_max=args.exclude_max,
            pairing_mode=args.pairing_mode,
        )

    if run_ffhq:
        prepare_ffhq_dataset(
            out_dir=args.ffhq_out,
            target_dir=args.target_dir,
            ffhq_num=args.ffhq_num,
            image_size=args.image_size,
            ffhq_repo=args.ffhq_repo,
            ffhq_split=args.ffhq_split,
            hf_endpoint=args.hf_endpoint,
            pairing_mode=args.pairing_mode,
        )


if __name__ == "__main__":
    main()
