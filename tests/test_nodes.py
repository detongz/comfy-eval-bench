"""Tests for the EvalMetadataLogger ComfyUI custom node."""

import json
import os
import tempfile
import unittest

import comfy_eval_nodes
from comfy_eval_nodes import (
    EvalMetadataLogger,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    collect_vram_metrics,
)


class _DummyTensor:
    def __init__(self, shape):
        self.shape = shape


class TestEvalMetadataLoggerNode(unittest.TestCase):
    def test_comfyui_mappings_and_contract(self) -> None:
        self.assertIn("EvalMetadataLogger", NODE_CLASS_MAPPINGS)
        self.assertIs(NODE_CLASS_MAPPINGS["EvalMetadataLogger"], EvalMetadataLogger)
        self.assertIn("EvalMetadataLogger", NODE_DISPLAY_NAME_MAPPINGS)

        input_types = EvalMetadataLogger.INPUT_TYPES()
        self.assertIn("required", input_types)
        required = input_types["required"]
        for key in (
            "image",
            "seed",
            "base_model",
            "lora_model_weight",
            "lora_clip_weight",
            "controlnet_type",
            "controlnet_strength",
            "sampler",
            "scheduler",
            "steps",
            "cfg",
            "latency_ms",
        ):
            self.assertIn(key, required)

        self.assertEqual(EvalMetadataLogger.RETURN_TYPES, ("IMAGE", "STRING", "STRING"))
        self.assertEqual(EvalMetadataLogger.FUNCTION, "log_metadata")
        self.assertTrue(hasattr(EvalMetadataLogger, EvalMetadataLogger.FUNCTION))

    def test_log_metadata_writes_structured_sidecar_and_passthrough(self) -> None:
        node = EvalMetadataLogger()
        dummy_img = _DummyTensor((1, 1024, 1024, 3))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_img, sidecar_path, metadata_json = node.log_metadata(
                image=dummy_img,
                output_dir=tmpdir,
                filename_prefix="dual_scene_01_openpose",
                seed=1042,
                base_model="sdxl_anime_base_v1.safetensors",
                lora_model_weight=0.75,
                lora_clip_weight=0.55,
                controlnet_type="openpose",
                controlnet_strength=0.72,
                sampler="dpmpp_2m_sde",
                scheduler="karras",
                steps=28,
                cfg=6.5,
                latency_ms=1432.5,
                primary_lora_name="char_a_v2.safetensors",
                secondary_lora_name="char_b_v2.safetensors",
                secondary_lora_model_weight=0.72,
                secondary_lora_clip_weight=0.50,
                variant_id="openpose_ctrl",
                case_id="dual_scene_01",
                category="dual_character_interaction",
            )

            self.assertIs(out_img, dummy_img)
            self.assertTrue(os.path.isfile(sidecar_path))
            self.assertTrue(sidecar_path.endswith("dual_scene_01_openpose_seed1042.eval.json"))

            with open(sidecar_path, "r", encoding="utf-8") as handle:
                disk_payload = json.load(handle)
            parsed_json = json.loads(metadata_json)
            self.assertEqual(disk_payload, parsed_json)

            self.assertEqual(disk_payload["seed"], 1042)
            self.assertEqual(disk_payload["base_model"], "sdxl_anime_base_v1.safetensors")
            self.assertAlmostEqual(disk_payload["lora_model_weight"], 0.75)
            self.assertAlmostEqual(disk_payload["lora_clip_weight"], 0.55)
            self.assertEqual(disk_payload["controlnet_type"], "openpose")
            self.assertAlmostEqual(disk_payload["controlnet_strength"], 0.72)
            self.assertEqual(disk_payload["sampler"], "dpmpp_2m_sde")
            self.assertEqual(disk_payload["scheduler"], "karras")
            self.assertEqual(disk_payload["steps"], 28)
            self.assertAlmostEqual(disk_payload["cfg"], 6.5)
            self.assertAlmostEqual(disk_payload["latency_ms"], 1432.5)
            self.assertEqual(
                disk_payload["image_shape"],
                {"batch": 1, "height": 1024, "width": 1024, "channels": 3},
            )
            self.assertIn("vram", disk_payload)
            self.assertIn("peak_vram_mb", disk_payload["vram"])

    def test_vram_metrics_degrades_gracefully(self) -> None:
        metrics = collect_vram_metrics()
        self.assertIn("device_backend", metrics)
        self.assertIn("peak_vram_mb", metrics)
        self.assertIn("allocated_vram_mb", metrics)
        self.assertIsNotNone(comfy_eval_nodes.NODE_CLASS_MAPPINGS)

    def test_root_package_exports_comfyui_mappings(self) -> None:
        import importlib.util

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        init_path = os.path.join(repo_root, "__init__.py")
        spec = importlib.util.spec_from_file_location("comfy_eval_bench_root", init_path)
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertIn("NODE_CLASS_MAPPINGS", module.__all__)
        self.assertIn("NODE_DISPLAY_NAME_MAPPINGS", module.__all__)
        self.assertIn("EvalMetadataLogger", module.NODE_CLASS_MAPPINGS)
        self.assertIn("EvalMetadataLogger", module.NODE_DISPLAY_NAME_MAPPINGS)

    def test_pyproject_comfy_registry_metadata_and_assets(self) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pyproject_path = os.path.join(repo_root, "pyproject.toml")
        with open(pyproject_path, "r", encoding="utf-8") as fh:
            text = fh.read()

        for expected in (
            'name = "comfy-eval-bench"',
            'version = "0.2.0"',
            'license = {text = "MIT"}',
            'Repository = "https://github.com/detongz/comfy-eval-bench"',
            "[tool.comfy]",
            'PublisherId = "detongz"',
            'DisplayName = "Comfy Eval Bench"',
            'Icon = "https://raw.githubusercontent.com/detongz/comfy-eval-bench/main/docs/assets/icon.svg"',
        ):
            self.assertIn(expected, text)

        try:
            import tomllib  # type: ignore
        except ImportError:
            tomllib = None
        if tomllib is not None:
            parsed = tomllib.loads(text)
            self.assertEqual(parsed["project"]["name"], "comfy-eval-bench")
            self.assertEqual(parsed["project"]["version"], "0.2.0")
            self.assertEqual(parsed["tool"]["comfy"]["PublisherId"], "detongz")

        for rel_asset in (
            "docs/assets/icon.svg",
            "docs/assets/pipeline-architecture.svg",
            "docs/assets/blind-eval-board-preview.png",
            "docs/case-study-multi-ref-and-wan22.md",
            "docs/showcase/ai-mascot-sway/ATTRIBUTION.md",
            "docs/showcase/ai-mascot-sway/duo-canonical-sway.gif",
            "docs/showcase/ai-mascot-sway/round1-qa-failure-analysis.jpg",
            "docs/showcase/ai-mascot-sway/round2-qa-verified.jpg",
            "docs/showcase/ai-mascot-sway/wan22-i2v-comparison.jpg",
        ):
            asset_path = os.path.join(repo_root, rel_asset)
            self.assertTrue(os.path.isfile(asset_path), "Missing asset: {}".format(rel_asset))
            self.assertGreater(os.path.getsize(asset_path), 0)


if __name__ == "__main__":
    unittest.main()
