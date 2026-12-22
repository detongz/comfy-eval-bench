"""End-to-end tests for --mock runner, idempotent resume, blind board, and summarize."""

import csv
import json
import os
import tempfile
import unittest

from comfy_eval_bench.blind_board import generate_blind_board
from comfy_eval_bench.cli import main as cli_main
from comfy_eval_bench.runner import load_manifest, run_matrix
from comfy_eval_bench.summarize import render_summary_markdown, summarize_results

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATRIX_PATH = os.path.join(REPO_ROOT, "examples", "matrix_openpose_vs_depth.json")


class TestEvalPipelineEndToEnd(unittest.TestCase):
    def test_mock_run_and_idempotent_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res1 = run_matrix(matrix_path=MATRIX_PATH, out_dir=tmpdir, mock=True)
            # 4 cases * 2 seeds * 2 variants = 16 runs
            self.assertEqual(res1["mode"], "mock")
            self.assertEqual(res1["total_planned"], 16)
            self.assertEqual(res1["succeeded"], 16)
            self.assertEqual(res1["skipped_existing"], 0)
            self.assertEqual(res1["failed"], 0)

            manifest_records = load_manifest(res1["manifest_path"])
            self.assertEqual(len(manifest_records), 16)
            for rec in manifest_records:
                self.assertEqual(rec["mode"], "mock")
                self.assertTrue(rec["synthetic"])
                self.assertTrue(os.path.isfile(os.path.join(tmpdir, rec["image_path"])))
                self.assertTrue(os.path.isfile(os.path.join(tmpdir, rec["sidecar_path"])))
                self.assertFalse(os.path.isabs(rec["sidecar_path"]))
                self.assertTrue(rec["sidecar_path"].startswith("sidecars" + os.sep))
                patched_wf_path = os.path.join(tmpdir, rec["patched_workflow_path"])
                with open(patched_wf_path, "r", encoding="utf-8") as wf_fh:
                    patched_wf = json.load(wf_fh)
                for node in patched_wf.values():
                    if node.get("class_type") == "EvalMetadataLogger":
                        wf_out_dir = node["inputs"]["output_dir"]
                        self.assertFalse(os.path.isabs(wf_out_dir))
                        self.assertNotIn("..", wf_out_dir)
                # Ensure mock SVG does not leak variant IDs onto blind preview
                with open(os.path.join(tmpdir, rec["image_path"]), "r", encoding="utf-8") as f:
                    svg = f.read()
                self.assertIn("MOCK SYNTHETIC SAMPLE", svg)
                self.assertNotIn("openpose_ctrl", svg)
                self.assertNotIn("depth_ctrl", svg)

            # Second run resumes idempotently and skips all 16
            res2 = run_matrix(matrix_path=MATRIX_PATH, out_dir=tmpdir, mock=True)
            self.assertEqual(res2["succeeded"], 0)
            self.assertEqual(res2["skipped_existing"], 16)
            self.assertEqual(len(load_manifest(res1["manifest_path"])), 16)

            # Category filter works
            out_cat = os.path.join(tmpdir, "filtered")
            res_cat = run_matrix(
                matrix_path=MATRIX_PATH,
                out_dir=out_cat,
                mock=True,
                categories_filter=["hand_pose"],
            )
            self.assertEqual(res_cat["total_planned"], 4)
            self.assertEqual(res_cat["succeeded"], 4)

    def test_blind_board_determinism_and_no_variant_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_res = run_matrix(matrix_path=MATRIX_PATH, out_dir=tmpdir, mock=True)
            html1 = os.path.join(tmpdir, "board1.html")
            key1 = os.path.join(tmpdir, "key1.json")
            html2 = os.path.join(tmpdir, "board2.html")
            key2 = os.path.join(tmpdir, "key2.json")

            b1 = generate_blind_board(
                manifest_path=run_res["manifest_path"],
                out_html_path=html1,
                key_out_path=key1,
                salt="fixed-test-salt",
            )
            b2 = generate_blind_board(
                manifest_path=run_res["manifest_path"],
                out_html_path=html2,
                key_out_path=key2,
                salt="fixed-test-salt",
            )
            self.assertEqual(b1["pair_count"], 8)
            self.assertEqual(b2["pair_count"], 8)
            self.assertTrue(b1["is_mock"])

            with open(key1, "r", encoding="utf-8") as f1, open(key2, "r", encoding="utf-8") as f2:
                k1 = json.load(f1)
                k2 = json.load(f2)
            self.assertEqual(k1["pairs"], k2["pairs"])

            with open(html1, "r", encoding="utf-8") as fh:
                html_text = fh.read()
            # Critical blinding invariant: variant names must NOT appear anywhere in HTML
            self.assertNotIn("openpose_ctrl", html_text)
            self.assertNotIn("depth_ctrl", html_text)
            # All 4 rubric dimensions & voting buttons present
            for label in (
                "Character Consistency",
                "Face & Hand Quality",
                "Prompt Adherence",
                "Stray-Line Artifacts",
                "Both Fail",
                "Export JSON",
                "Export CSV",
            ):
                self.assertIn(label, html_text)

    def test_summarize_json_and_csv_votes_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc_run = cli_main(
                ["run", "--matrix", MATRIX_PATH, "--out-dir", tmpdir, "--mock"]
            )
            self.assertEqual(rc_run, 0)

            manifest_path = os.path.join(tmpdir, "manifest.jsonl")
            html_path = os.path.join(tmpdir, "blind_eval_board.html")
            key_path = os.path.join(tmpdir, "blind_key.json")

            rc_board = cli_main(
                ["board", "--manifest", manifest_path, "--out-html", html_path]
            )
            self.assertEqual(rc_board, 0)
            self.assertTrue(os.path.isfile(html_path))
            self.assertTrue(os.path.isfile(key_path))

            with open(key_path, "r", encoding="utf-8") as fh:
                key_data = json.load(fh)
            pairs = key_data["pairs"]
            self.assertEqual(len(pairs), 8)

            # Construct deterministic votes where depth_ctrl wins 5, openpose_ctrl wins 1,
            # 1 Tie, 1 Both Fail
            votes_list = []
            for idx, p in enumerate(pairs):
                if idx < 5:
                    choice = "A" if p["left_variant"] == "depth_ctrl" else "B"
                elif idx == 5:
                    choice = "A" if p["left_variant"] == "openpose_ctrl" else "B"
                elif idx == 6:
                    choice = "Tie"
                else:
                    choice = "Both Fail"
                votes_list.append(
                    {
                        "pair_id": p["pair_id"],
                        "case_id": p["case_id"],
                        "category": p["category"],
                        "seed": p["seed"],
                        "overall": choice,
                        "dimensions": {
                            "character_consistency": choice,
                            "face_hand_quality": "Tie",
                            "prompt_adherence": choice,
                            "stray_line_artifacts": choice,
                        },
                        "notes": "synthetic test vote {}".format(idx),
                    }
                )

            votes_json_path = os.path.join(tmpdir, "votes.json")
            with open(votes_json_path, "w", encoding="utf-8") as fh:
                json.dump({"experiment_name": "test", "votes": votes_list}, fh)

            out_md = os.path.join(tmpdir, "summary.md")
            out_json = os.path.join(tmpdir, "summary.json")
            rc_sum = cli_main(
                [
                    "summarize",
                    "--votes",
                    votes_json_path,
                    "--key",
                    key_path,
                    "--manifest",
                    manifest_path,
                    "--out-md",
                    out_md,
                    "--out-json",
                    out_json,
                ]
            )
            self.assertEqual(rc_sum, 0)

            with open(out_json, "r", encoding="utf-8") as fh:
                summary = json.load(fh)

            self.assertTrue(summary["is_mock"])
            self.assertEqual(summary["matched_votes"], 8)
            self.assertEqual(summary["overall"]["depth_ctrl"]["wins"], 5)
            self.assertEqual(summary["overall"]["depth_ctrl"]["losses"], 1)
            self.assertEqual(summary["overall"]["depth_ctrl"]["ties"], 1)
            self.assertEqual(summary["overall"]["depth_ctrl"]["both_fail"], 1)
            self.assertEqual(summary["overall"]["openpose_ctrl"]["wins"], 1)
            self.assertEqual(summary["overall"]["openpose_ctrl"]["losses"], 5)
            self.assertIsNotNone(summary["runtime"]["depth_ctrl"]["mean_latency_ms"])
            self.assertIsNotNone(summary["runtime"]["openpose_ctrl"]["p95_latency_ms"])

            md_text = render_summary_markdown(summary)
            self.assertIn("Overall Pairwise Win Rate & Latency", md_text)
            self.assertIn("Character Consistency", md_text)
            self.assertIn("mock (synthetic)", md_text)

            # Also verify CSV export parsing gives identical overall tallies
            votes_csv_path = os.path.join(tmpdir, "votes.csv")
            with open(votes_csv_path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    [
                        "pair_id",
                        "case_id",
                        "category",
                        "seed",
                        "reviewer",
                        "overall",
                        "dim_character_consistency",
                        "dim_face_hand_quality",
                        "dim_prompt_adherence",
                        "dim_stray_line_artifacts",
                        "notes",
                        "updated_at_utc",
                    ]
                )
                for v in votes_list:
                    writer.writerow(
                        [
                            v["pair_id"],
                            v["case_id"],
                            v["category"],
                            v["seed"],
                            "tester",
                            v["overall"],
                            v["dimensions"]["character_consistency"],
                            v["dimensions"]["face_hand_quality"],
                            v["dimensions"]["prompt_adherence"],
                            v["dimensions"]["stray_line_artifacts"],
                            v["notes"],
                            "",
                        ]
                    )

            csv_summary = summarize_results(
                votes_path=votes_csv_path,
                key_path=key_path,
                manifest_path=manifest_path,
            )
            self.assertEqual(csv_summary["overall"], summary["overall"])
            self.assertEqual(csv_summary["by_dimension"], summary["by_dimension"])


if __name__ == "__main__":
    unittest.main()
