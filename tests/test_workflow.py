"""Tests for API-format ComfyUI workflow loading, validation, and patching."""

import copy
import os
import unittest

from comfy_eval_bench.workflow import (
    WorkflowError,
    apply_eval_parameters,
    extract_eval_summary_fields,
    load_workflow_template,
    validate_workflow_graph,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW_PATH = os.path.join(
    REPO_ROOT, "workflows", "dual_character_lora_controlnet_eval.json"
)


class TestWorkflowPatching(unittest.TestCase):
    def test_load_and_validate_reference_workflow(self) -> None:
        graph = load_workflow_template(WORKFLOW_PATH)
        self.assertIn("1", graph)
        self.assertIn("27", graph)
        self.assertEqual(graph["27"]["class_type"], "EvalMetadataLogger")

    def test_validate_rejects_dangling_node_link(self) -> None:
        graph = load_workflow_template(WORKFLOW_PATH)
        broken = copy.deepcopy(graph)
        broken["2"]["inputs"]["model"] = ["999", 0]
        with self.assertRaises(WorkflowError):
            validate_workflow_graph(broken)

    def test_apply_eval_parameters_by_title_and_seed(self) -> None:
        graph = load_workflow_template(WORKFLOW_PATH)
        patched, fp1 = apply_eval_parameters(
            graph=graph,
            seed=7777,
            case_patches={
                "@title:CharB_LoRA": {
                    "strength_model": 0.0,
                    "strength_clip": 0.0,
                }
            },
            variant_patches={
                "@title:Primary_ControlNet_Loader": {
                    "control_net_name": "controlnet_depth_sdxl_v1.safetensors"
                },
                "@title:Primary_ControlNet_Apply": {"strength": 0.68},
                "@title:Eval_Metadata_Logger": {
                    "controlnet_type": "depth",
                    "controlnet_strength": 0.68,
                },
            },
            eval_metadata={
                "variant_id": "depth_ctrl",
                "case_id": "portrait_01",
                "category": "single_portrait",
            },
        )
        # Seed propagated to both Stage-1 and Stage-2 KSamplers and EvalMetadataLogger
        self.assertEqual(patched["20"]["inputs"]["seed"], 7777)
        self.assertEqual(patched["25"]["inputs"]["seed"], 7777)
        self.assertEqual(patched["27"]["inputs"]["seed"], 7777)

        # Case & variant patches applied
        self.assertEqual(patched["3"]["inputs"]["strength_model"], 0.0)
        self.assertEqual(patched["18"]["inputs"]["strength"], 0.68)
        self.assertEqual(patched["27"]["inputs"]["controlnet_type"], "depth")
        self.assertEqual(patched["27"]["inputs"]["variant_id"], "depth_ctrl")

        # Fingerprint is deterministic for identical inputs and changes on seed change
        _, fp1_repeat = apply_eval_parameters(
            graph=graph,
            seed=7777,
            case_patches={
                "@title:CharB_LoRA": {
                    "strength_model": 0.0,
                    "strength_clip": 0.0,
                }
            },
            variant_patches={
                "@title:Primary_ControlNet_Loader": {
                    "control_net_name": "controlnet_depth_sdxl_v1.safetensors"
                },
                "@title:Primary_ControlNet_Apply": {"strength": 0.68},
                "@title:Eval_Metadata_Logger": {
                    "controlnet_type": "depth",
                    "controlnet_strength": 0.68,
                },
            },
            eval_metadata={
                "variant_id": "depth_ctrl",
                "case_id": "portrait_01",
                "category": "single_portrait",
            },
        )
        self.assertEqual(fp1, fp1_repeat)

        _, fp2 = apply_eval_parameters(graph=graph, seed=8888)
        self.assertNotEqual(fp1, fp2)

        fields = extract_eval_summary_fields(patched)
        self.assertEqual(fields["seed"], 7777)
        self.assertEqual(fields["controlnet_type"], "depth")
        self.assertAlmostEqual(fields["controlnet_strength"], 0.68)
        self.assertEqual(fields["sampler"], "dpmpp_2m_sde")


if __name__ == "__main__":
    unittest.main()
