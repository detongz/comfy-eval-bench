"""Tests for the EvalMetadataLogger ComfyUI custom node."""

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import comfy_eval_nodes
from comfy_eval_nodes import (
    EvalMetadataLogger,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    _resolve_safe_output_dir,
    collect_vram_metrics,
)


def _fake_folder_paths(output_root: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(get_output_directory=lambda: output_root)


def _call_logger(node: EvalMetadataLogger, output_dir: str, filename_prefix: str = "eval_sample", seed: int = 1042, **kwargs):
    return node.log_metadata(
        image=kwargs.pop("image", _DummyTensor((1, 1024, 1024, 3))),
        output_dir=output_dir,
        filename_prefix=filename_prefix,
        seed=seed,
        base_model=kwargs.pop("base_model", "sdxl_anime_base_v1.safetensors"),
        lora_model_weight=kwargs.pop("lora_model_weight", 0.75),
        lora_clip_weight=kwargs.pop("lora_clip_weight", 0.55),
        controlnet_type=kwargs.pop("controlnet_type", "openpose"),
        controlnet_strength=kwargs.pop("controlnet_strength", 0.72),
        sampler=kwargs.pop("sampler", "dpmpp_2m_sde"),
        scheduler=kwargs.pop("scheduler", "karras"),
        steps=kwargs.pop("steps", 28),
        cfg=kwargs.pop("cfg", 6.5),
        latency_ms=kwargs.pop("latency_ms", 1432.5),
        **kwargs,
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
            with mock.patch.dict(sys.modules, {"folder_paths": _fake_folder_paths(tmpdir)}):
                out_img, sidecar_path, metadata_json = _call_logger(
                    node,
                    image=dummy_img,
                    output_dir="eval/run1",
                    filename_prefix="dual_scene_01_openpose",
                    seed=1042,
                    primary_lora_name="char_a_v2.safetensors",
                    secondary_lora_name="char_b_v2.safetensors",
                    secondary_lora_model_weight=0.72,
                    secondary_lora_clip_weight=0.50,
                    variant_id="openpose_ctrl",
                    case_id="dual_scene_01",
                    category="dual_character_interaction",
                )

            real_root = os.path.realpath(tmpdir)
            self.assertIs(out_img, dummy_img)
            self.assertTrue(os.path.isfile(sidecar_path))
            self.assertEqual(
                os.path.realpath(sidecar_path),
                os.path.join(real_root, "eval", "run1", "dual_scene_01_openpose_seed1042.eval.json"),
            )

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

    def test_output_dir_allows_empty_and_relative_subfolders(self) -> None:
        node = EvalMetadataLogger()
        with tempfile.TemporaryDirectory() as tmpdir:
            real_root = os.path.realpath(tmpdir)
            with mock.patch.dict(sys.modules, {"folder_paths": _fake_folder_paths(tmpdir)}):
                for rel_dir, expected_rel in (
                    ("", ()),
                    ("   ", ()),
                    ("eval", ("eval",)),
                    ("eval/run1", ("eval", "run1")),
                    ("eval/./run2/", ("eval", "run2")),
                ):
                    _, sidecar_path, _ = _call_logger(
                        node,
                        output_dir=rel_dir,
                        filename_prefix="safe_case",
                        seed=7,
                    )
                    expected = os.path.join(real_root, *expected_rel, "safe_case_seed7.eval.json")
                    self.assertEqual(os.path.realpath(sidecar_path), expected)
                    self.assertTrue(os.path.isfile(sidecar_path))

    def test_output_dir_rejects_absolute_and_traversal_paths(self) -> None:
        node = EvalMetadataLogger()
        with tempfile.TemporaryDirectory() as root_dir, tempfile.TemporaryDirectory() as outside_dir:
            bad_paths = [
                outside_dir,
                "/tmp/evil_comfy_eval",
                "/eval",
                "\\eval",
                "C:\\Windows\\Temp",
                "C:evil",
                "../outside",
                "..\\outside",
                "eval/..",
                "eval/../../outside",
                "eval/sub/../other",
                "eval\x00evil",
            ]
            with mock.patch.dict(sys.modules, {"folder_paths": _fake_folder_paths(root_dir)}):
                for bad in bad_paths:
                    with self.assertRaises(ValueError, msg="Expected rejection for {!r}".format(bad)):
                        _call_logger(node, output_dir=bad)
            self.assertEqual(os.listdir(outside_dir), [])
            self.assertEqual(os.listdir(root_dir), [])

    def test_output_dir_rejects_symlink_escapes(self) -> None:
        node = EvalMetadataLogger()
        with tempfile.TemporaryDirectory() as parent_dir:
            root_dir = os.path.join(parent_dir, "output")
            sibling_dir = os.path.join(parent_dir, "output_evil")
            outside_file = os.path.join(sibling_dir, "target.json")
            os.makedirs(root_dir)
            os.makedirs(sibling_dir)
            with open(outside_file, "w", encoding="utf-8") as fh:
                fh.write("original")

            link_dir = os.path.join(root_dir, "escape_dir")
            eval_dir = os.path.join(root_dir, "eval")
            os.makedirs(eval_dir)
            link_file = os.path.join(eval_dir, "sym_case_seed9.eval.json")
            try:
                os.symlink(sibling_dir, link_dir)
                os.symlink(outside_file, link_file)
            except (NotImplementedError, OSError):
                self.skipTest("Symlinks not supported in this environment")

            with mock.patch.dict(sys.modules, {"folder_paths": _fake_folder_paths(root_dir)}):
                # Directory symlink pointing to sibling with shared prefix
                with self.assertRaises(ValueError):
                    _call_logger(node, output_dir="escape_dir")
                with self.assertRaises(ValueError):
                    _call_logger(node, output_dir="escape_dir/nested")
                # Sidecar file symlink pointing outside output root
                with self.assertRaises(ValueError):
                    _call_logger(node, output_dir="eval", filename_prefix="sym_case", seed=9)

            self.assertFalse(os.path.exists(os.path.join(sibling_dir, "nested")))
            with open(outside_file, "r", encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "original")

    def test_filename_prefix_traversal_stays_inside_output_dir(self) -> None:
        node = EvalMetadataLogger()
        with tempfile.TemporaryDirectory() as tmpdir:
            real_root = os.path.realpath(tmpdir)
            with mock.patch.dict(sys.modules, {"folder_paths": _fake_folder_paths(tmpdir)}):
                for bad_prefix in ("../../evil", "..\\evil", "a/b/c", "..", ".hidden"):
                    _, sidecar_path, _ = _call_logger(
                        node,
                        output_dir="eval",
                        filename_prefix=bad_prefix,
                        seed=12,
                    )
                    self.assertEqual(
                        os.path.dirname(os.path.realpath(sidecar_path)),
                        os.path.join(real_root, "eval"),
                    )
                    self.assertEqual(
                        os.path.commonpath([real_root, os.path.realpath(sidecar_path)]),
                        real_root,
                    )

    def test_resolve_safe_output_dir_handles_commonpath_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch("comfy_eval_nodes.os.path.commonpath", side_effect=ValueError("different drives")):
                with self.assertRaises(ValueError):
                    _resolve_safe_output_dir("eval", base_output_dir=tmpdir)

    def test_log_metadata_standalone_rejects_absolute_path(self) -> None:
        node = EvalMetadataLogger()
        with tempfile.TemporaryDirectory() as outside_dir:
            with mock.patch.dict(sys.modules, {"folder_paths": None}):
                with self.assertRaises(ValueError):
                    _call_logger(node, output_dir=outside_dir)
            self.assertEqual(os.listdir(outside_dir), [])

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
            "docs/assets/pipeline-architecture.png",
            "docs/assets/blind-eval-board-preview.png",
        ):
            asset_path = os.path.join(repo_root, rel_asset)
            self.assertTrue(os.path.isfile(asset_path), "Missing asset: {}".format(rel_asset))
            self.assertGreater(os.path.getsize(asset_path), 0)


if __name__ == "__main__":
    unittest.main()
