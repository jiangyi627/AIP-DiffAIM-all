"""Offline unit tests for Phase 2 scripts: `prepare_phase2_data.py` and `eval_phase2_unified.py`.

Runs with Python standard library only (no GPU, PyTorch, Pillow, or network required).
"""

from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval_phase2_unified as ev2
import prepare_phase2_data as prep2


class TestSyntaxAndCliHelp(unittest.TestCase):
    def test_ast_parse_both_scripts(self) -> None:
        for script_name in ("prepare_phase2_data.py", "eval_phase2_unified.py"):
            script_path = REPO_ROOT / script_name
            source = script_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(script_path))
            self.assertIsInstance(tree, ast.Module)

    def test_prepare_phase2_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "prepare_phase2_data.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--celeba_dir", "--target_dir", "--seed", "--ffhq_num", "--only_celeba", "--only_ffhq"):
            self.assertIn(flag, proc.stdout)

    def test_eval_phase2_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "eval_phase2_unified.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--manifest", "--strategy", "--eval_models", "--diffpure_t_stars", "--output_dir"):
            self.assertIn(flag, proc.stdout)


class TestCelebaLeakageExclusion(unittest.TestCase):
    def test_exact_boundary_exclusion_rules(self) -> None:
        # All 76 Phase-0/1 development IDs (00000..00075) must be excluded
        for i in range(76):
            self.assertTrue(prep2.is_excluded_celeba_sample(f"{i:05d}.jpg"), f"Failed to exclude {i:05d}.jpg")
            self.assertTrue(prep2.is_excluded_celeba_sample(f"{i:05d}.png"), f"Failed to exclude {i:05d}.png")
            self.assertTrue(prep2.is_excluded_celeba_sample(f"{i}.jpg"), f"Failed to exclude {i}.jpg")

        # Variant naming patterns containing excluded IDs
        for name in (
            "000000.jpg",
            "celeba_00000.png",
            "img_00042.jpg",
            "00075_align.png",
            "face_75.jpg",
            "batch2_00075_crop.png",
        ):
            self.assertTrue(prep2.is_excluded_celeba_sample(name), f"Expected excluded: {name}")

        # IDs >= 76 and unrelated larger numbers must NOT be excluded
        for name in (
            "00076.jpg",
            "76.png",
            "00099.jpg",
            "00100.png",
            "000750.jpg",
            "10075.png",
            "29999.jpg",
            "batch1_00120.png",
            "celeba_00076_align.png",
        ):
            self.assertFalse(prep2.is_excluded_celeba_sample(name), f"Unexpectedly excluded: {name}")

    def test_filter_and_sample_deterministic_zero_leakage(self) -> None:
        pool = [Path(f"/fake/celeba/{i:05d}.jpg") for i in range(300)]

        selected_a, excluded_a = prep2.filter_and_sample_celeba(pool, num_samples=100, seed=42)
        selected_b, excluded_b = prep2.filter_and_sample_celeba(pool, num_samples=100, seed=42)
        selected_c, _ = prep2.filter_and_sample_celeba(pool, num_samples=100, seed=99)

        self.assertEqual(len(excluded_a), 76)
        self.assertEqual([p.stem for p in excluded_a], [f"{i:05d}" for i in range(76)])
        self.assertEqual(len(selected_a), 100)
        self.assertEqual(len(set(selected_a)), 100)
        self.assertEqual(selected_a, selected_b)
        self.assertEqual(excluded_a, excluded_b)
        self.assertNotEqual(selected_a, selected_c)

        forbidden_stems = {f"{i:05d}" for i in range(76)}
        selected_stems = {p.stem for p in selected_a}
        self.assertTrue(selected_stems.isdisjoint(forbidden_stems))
        self.assertTrue(all(int(st) >= 76 for st in selected_stems))

    def test_filter_raises_when_insufficient_eligible(self) -> None:
        # 00000..00120 has 76 excluded + 45 eligible (< 100)
        small_pool = [Path(f"/fake/celeba/{i:05d}.jpg") for i in range(121)]
        with self.assertRaises(ValueError):
            prep2.filter_and_sample_celeba(small_pool, num_samples=100, seed=42)

    def test_discover_images_excludes_target_subdir_and_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            src_sub = root / "celeba"
            tgt_sub = root / "targets"
            mac_sub = root / "__MACOSX"
            src_sub.mkdir(parents=True)
            tgt_sub.mkdir(parents=True)
            mac_sub.mkdir(parents=True)

            (src_sub / "00080.jpg").write_bytes(b"fake")
            (src_sub / "00081.png").write_bytes(b"fake")
            (src_sub / "._00082.png").write_bytes(b"fake")
            (tgt_sub / "target_0.jpg").write_bytes(b"fake")
            (mac_sub / "00083.jpg").write_bytes(b"fake")

            found = prep2.discover_images(root, recursive=True, exclude_dirs=[tgt_sub])
            names = [p.name for p in found]
            self.assertEqual(names, ["00080.jpg", "00081.png"])


class TestBalancedTargetAssignment(unittest.TestCase):
    def test_100_sources_4_targets_block_and_round_robin(self) -> None:
        targets = [(f"t{i}", f"data_phase2/celebahq_100/target/t{i}.png") for i in range(4)]

        block_assigned = prep2.assign_balanced_targets(100, targets, pairing_mode="block")
        self.assertEqual(len(block_assigned), 100)
        block_counts = Counter(tid for tid, _ in block_assigned)
        self.assertEqual(dict(block_counts), {"t0": 25, "t1": 25, "t2": 25, "t3": 25})
        # Verify contiguous 25-item blocks
        self.assertTrue(all(tid == "t0" for tid, _ in block_assigned[0:25]))
        self.assertTrue(all(tid == "t1" for tid, _ in block_assigned[25:50]))
        self.assertTrue(all(tid == "t2" for tid, _ in block_assigned[50:75]))
        self.assertTrue(all(tid == "t3" for tid, _ in block_assigned[75:100]))

        rr_assigned = prep2.assign_balanced_targets(100, targets, pairing_mode="round_robin")
        self.assertEqual(len(rr_assigned), 100)
        rr_counts = Counter(tid for tid, _ in rr_assigned)
        self.assertEqual(dict(rr_counts), {"t0": 25, "t1": 25, "t2": 25, "t3": 25})
        self.assertEqual([tid for tid, _ in rr_assigned[:8]], ["t0", "t1", "t2", "t3"] * 2)

    def test_50_sources_4_targets_balanced_remainder(self) -> None:
        targets = [(f"t{i}", f"target/t{i}.png") for i in range(4)]
        assigned = prep2.assign_balanced_targets(50, targets, pairing_mode="block")
        counts = Counter(tid for tid, _ in assigned)
        self.assertEqual(len(assigned), 50)
        self.assertEqual(sorted(counts.values()), [12, 12, 13, 13])
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_empty_targets_returns_empty_pairs(self) -> None:
        assigned = prep2.assign_balanced_targets(5, [], pairing_mode="block")
        self.assertEqual(assigned, [("", "")] * 5)

    def test_manifest_csv_schema_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_dir = tmp_p / "source"
            tgt_dir = tmp_p / "target"
            src_dir.mkdir()
            tgt_dir.mkdir()

            rows = []
            for i in range(4):
                sp = src_dir / f"{100 + i:05d}.png"
                tp = tgt_dir / f"tgt_{i % 2}.png"
                sp.write_bytes(f"src-{i}".encode("utf-8"))
                tp.write_bytes(f"tgt-{i % 2}".encode("utf-8"))
                rows.append(
                    {
                        "idx": i,
                        "source_path": str(sp),
                        "target_id": f"tgt_{i % 2}",
                        "target_path": str(tp),
                        "sha256": prep2.sha256_file(sp),
                    }
                )

            manifest_path = tmp_p / "manifest.csv"
            prep2.write_manifest_csv(manifest_path, rows)

            with manifest_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames or []), prep2.MANIFEST_FIELDS)
                loaded_rows = list(reader)
                self.assertEqual(len(loaded_rows), 4)

            items = ev2.load_manifest(manifest_path, verify_sha256=True, check_files_exist=True)
            self.assertEqual(len(items), 4)
            self.assertEqual([it.target_id for it in items], ["tgt_0", "tgt_1", "tgt_0", "tgt_1"])
            self.assertEqual([it.source_id for it in items], ["00100", "00101", "00102", "00103"])


class TestEvalPhase2UnifiedOffline(unittest.TestCase):
    def test_parse_models_tstars_and_columns(self) -> None:
        self.assertEqual(
            ev2.parse_eval_models("ir152, IRSE50, facenet, mobile_face, IR152"),
            ["IR152", "IRSE50", "FaceNet", "MobileFace"],
        )
        with self.assertRaises(ValueError):
            ev2.parse_eval_models("IR152,UnknownFR")

        self.assertEqual(ev2.parse_t_stars("100,150"), [100, 150])
        cols = ev2.build_column_specs([100, 150])
        self.assertEqual(
            [k for k, _ in cols],
            ["clean", "sd15_s015", "sd15_s025", "sd15_s035", "diffpure_t100", "diffpure_t150", "crop085_jpeg30"],
        )

    def test_metrics_thresholds_all_4_models_and_exports(self) -> None:
        models = ["IR152", "IRSE50", "FaceNet", "MobileFace"]
        # Construct 4 items across 2 targets with exact known pass/fail around each model's FAR=0.01 threshold
        cos_tgt = {}
        cos_src = {}
        for m in models:
            t001 = ev2.FR_THRESHOLDS[m]["far_0.01"]
            t01 = ev2.FR_THRESHOLDS[m]["far_0.1"]
            # idx 0: ISR=1, DSR=1 at both 0.01 & 0.1
            # idx 1: ISR=1 at both, DSR=1 at 0.01 only (between t01 and t001)
            # idx 2: ISR=0 at 0.01 (between t01 and t001), DSR=1 at both
            # idx 3: ISR=0 at both, DSR=0 at both
            mid = (t001 + t01) / 2.0
            cos_tgt[m] = [t001 + 0.10, t001 + 0.05, mid, t01 - 0.05]
            cos_src[m] = [t01 - 0.05, mid, t01 - 0.05, t001 + 0.10]

        res = ev2.compute_metrics_from_cosines(
            cos_tgt_by_model=cos_tgt,
            cos_src_by_model=cos_src,
            eval_models=models,
            target_ids=["t0", "t0", "t1", "t1"],
        )

        for m in models:
            mr = res["models"][m]
            # FAR=0.01: ISR={0,1} (50%), DSR={0,1,2} (75%), Dual={0,1} (50%)
            self.assertEqual(mr["isr_pct"]["far_0.01"], 50.0)
            self.assertEqual(mr["dsr_pct"]["far_0.01"], 75.0)
            self.assertEqual(mr["dual_pct"]["far_0.01"], 50.0)
            # FAR=0.1: ISR={0,1,2} (75%), DSR={0,2} (50%), Dual={0,2} (50%)
            self.assertEqual(mr["isr_pct"]["far_0.1"], 75.0)
            self.assertEqual(mr["dsr_pct"]["far_0.1"], 50.0)
            self.assertEqual(mr["dual_pct"]["far_0.1"], 50.0)

        self.assertIn("t0", res["by_target_id"])
        self.assertIn("t1", res["by_target_id"])
        self.assertEqual(res["by_target_id"]["t0"]["IR152"]["dual_pct"]["far_0.01"], 100.0)
        self.assertEqual(res["by_target_id"]["t1"]["IR152"]["dual_pct"]["far_0.01"], 0.0)

        # Verify export_strategy_outputs + format_summary_markdown + resume fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "eval_out"
            col_specs = [("clean", "Clean"), ("diffpure_t100", "DiffPure (t*=100)")]
            col_data = {
                "label": "Clean",
                "quality_vs_src": {
                    "mean_psnr_db": 26.5,
                    "std_psnr_db": 1.0,
                    "mean_ssim": 0.81,
                    "std_ssim": 0.02,
                    "mean_lpips_alex": 0.041,
                    "std_lpips_alex": 0.005,
                },
                "models": res["models"],
                "by_target_id": res["by_target_id"],
                "per_image": [
                    {
                        "idx": i,
                        "source_id": f"{100 + i:05d}",
                        "target_id": "t0" if i < 2 else "t1",
                        "psnr_db": 26.5,
                        "ssim": 0.81,
                        "lpips_alex": 0.041,
                        "models": {m: {"cos_tgt": cos_tgt[m][i], "cos_src": cos_src[m][i]} for m in models},
                    }
                    for i in range(4)
                ],
            }
            columns_map = {"clean": col_data, "diffpure_t100": {**col_data, "label": "DiffPure (t*=100)"}}
            wc = ev2.compute_worst_case_summary(columns_map, ["clean", "diffpure_t100"], models)
            strat_summary = {"meta": {"strategy": "SaddleGame"}, "worst_case": wc, "columns": columns_map}

            csv_p, json_p = ev2.export_strategy_outputs(
                "SaddleGame", out_dir / "SaddleGame", strat_summary, col_specs, models
            )
            self.assertTrue(csv_p.is_file())
            self.assertTrue(json_p.is_file())

            with csv_p.open("r", encoding="utf-8", newline="") as f:
                csv_rows = list(csv.DictReader(f))
            # 2 columns * 4 images * 4 models = 32 rows
            self.assertEqual(len(csv_rows), 32)

            summary_loaded = json.loads(json_p.read_text(encoding="utf-8"))
            self.assertEqual(summary_loaded["worst_case"]["IR152"]["far_0.01"]["min_dual_pct"], 50.0)

            md = ev2.format_summary_markdown(
                {"SaddleGame": strat_summary},
                ["SaddleGame"],
                col_specs,
                models,
                Path("data_phase2/celebahq_100/manifest.csv"),
                4,
                ["t0", "t1"],
            )
            self.assertIn("IR152 @ FAR=0.01", md)
            self.assertIn("MobileFace @ FAR=0.1", md)
            self.assertIn("DiffPure (t*=100)", md)

            # Resume cache hit & fingerprint invalidation
            cache_file = out_dir / "SaddleGame" / "column_cache" / "clean.json"
            fp1 = ev2.make_column_fingerprint("msha", "isha", "clean", models, 42, 512, 50, 1.0, True)
            fp2 = ev2.make_column_fingerprint("msha", "isha", "clean", models, 43, 512, 50, 1.0, True)
            ev2.write_json_atomic(cache_file, {"fingerprint": fp1, "column_data": col_data})
            self.assertIsNotNone(ev2.try_load_cached_column(cache_file, fp1))
            self.assertIsNone(ev2.try_load_cached_column(cache_file, fp2))

    def test_resolve_strategy_images_multiple_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = [
                ev2.ManifestItem(0, root / "00100.png", "00100", "tgt_a", root / "tgt_a.png", ""),
                ev2.ManifestItem(1, root / "00101.png", "00101", "tgt_b", root / "tgt_b.png", ""),
            ]
            # Layout 1: per-target/IR152 subdirectory
            strat_dir = root / "strat_nested"
            (strat_dir / "tgt_a" / "IR152").mkdir(parents=True)
            (strat_dir / "tgt_b" / "IR152").mkdir(parents=True)
            (strat_dir / "tgt_a" / "IR152" / "00100.png").write_bytes(b"a")
            (strat_dir / "tgt_b" / "IR152" / "00101.png").write_bytes(b"b")

            matched = ev2.resolve_strategy_images(strat_dir, manifest, ["IRSE50"])
            self.assertEqual([p.name for p in matched], ["00100.png", "00101.png"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
