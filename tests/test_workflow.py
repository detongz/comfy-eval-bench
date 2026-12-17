"""Tests for API-format and Web-UI ComfyUI workflows, validation, and patching."""

import copy
import json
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
UI_WORKFLOW_PATH = os.path.join(
    REPO_ROOT, "workflows", "dual_character_lora_controlnet_ui.json"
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


class TestComfyUIWebWorkflow(unittest.TestCase):
    def test_ui_workflow_schema_links_layout_and_parity_with_api_graph(self) -> None:
        with open(UI_WORKFLOW_PATH, "r", encoding="utf-8") as fh:
            ui = json.load(fh)

        for key in (
            "last_node_id",
            "last_link_id",
            "nodes",
            "links",
            "groups",
            "config",
            "extra",
            "version",
        ):
            self.assertIn(key, ui, "Missing top-level UI workflow key: {}".format(key))

        self.assertEqual(ui["version"], 0.4)
        self.assertIsInstance(ui["nodes"], list)
        self.assertIsInstance(ui["links"], list)
        self.assertIsInstance(ui["groups"], list)
        self.assertGreaterEqual(len(ui["groups"]), 5)

        nodes_by_id = {}
        boxes = []
        for node in ui["nodes"]:
            self.assertIsInstance(node["id"], int)
            self.assertNotIn(node["id"], nodes_by_id)
            self.assertIsInstance(node["type"], str)
            self.assertTrue(node["type"].strip())
            self.assertIsInstance(node["pos"], list)
            self.assertEqual(len(node["pos"]), 2)
            self.assertIsInstance(node["size"], list)
            self.assertEqual(len(node["size"]), 2)
            x, y = float(node["pos"][0]), float(node["pos"][1])
            w, h = float(node["size"][0]), float(node["size"][1])
            self.assertGreater(w, 0)
            self.assertGreater(h, 0)
            boxes.append((node["id"], x, y, x + w, y + h))
            nodes_by_id[node["id"]] = node

        # Verify no two nodes overlap on the canvas
        for idx in range(len(boxes)):
            id_a, ax1, ay1, ax2, ay2 = boxes[idx]
            for jdx in range(idx + 1, len(boxes)):
                id_b, bx1, by1, bx2, by2 = boxes[jdx]
                overlaps = not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)
                self.assertFalse(
                    overlaps,
                    "Nodes {} and {} overlap on canvas".format(id_a, id_b),
                )

        max_node_id = max(nodes_by_id.keys())
        self.assertGreaterEqual(ui["last_node_id"], max_node_id)

        links_by_id = {}
        ui_edges = set()
        for entry in ui["links"]:
            self.assertIsInstance(entry, list)
            self.assertEqual(len(entry), 6)
            link_id, src_id, src_slot, dst_id, dst_slot, data_type = entry
            self.assertIsInstance(link_id, int)
            self.assertNotIn(link_id, links_by_id)
            self.assertIn(src_id, nodes_by_id)
            self.assertIn(dst_id, nodes_by_id)

            src_node = nodes_by_id[src_id]
            dst_node = nodes_by_id[dst_id]
            self.assertLess(src_slot, len(src_node["outputs"]))
            self.assertLess(dst_slot, len(dst_node["inputs"]))

            src_out = src_node["outputs"][src_slot]
            dst_in = dst_node["inputs"][dst_slot]
            self.assertEqual(src_out["type"], data_type)
            self.assertEqual(dst_in["type"], data_type)
            self.assertIn(link_id, src_out["links"])
            self.assertEqual(dst_in["link"], link_id)

            links_by_id[link_id] = entry
            ui_edges.add((src_id, src_slot, dst_id, dst_slot))

        max_link_id = max(links_by_id.keys())
        self.assertGreaterEqual(ui["last_link_id"], max_link_id)

        # Reverse integrity check: zero dangling/broken links on every node slot
        for node_id, node in nodes_by_id.items():
            for slot_idx, inp in enumerate(node.get("inputs", [])):
                link_id = inp.get("link")
                self.assertIsNotNone(
                    link_id,
                    "Node {} input slot {} is unconnected".format(node_id, slot_idx),
                )
                self.assertIn(link_id, links_by_id)
                _, _, _, dst_id, dst_slot, _ = links_by_id[link_id]
                self.assertEqual((dst_id, dst_slot), (node_id, slot_idx))

            for slot_idx, out in enumerate(node.get("outputs", [])):
                for link_id in out.get("links", []):
                    self.assertIn(link_id, links_by_id)
                    _, src_id, src_slot, _, _, _ = links_by_id[link_id]
                    self.assertEqual((src_id, src_slot), (node_id, slot_idx))

        # Verify EvalMetadataLogger wiring and key hyperparameters
        logger_nodes = [n for n in ui["nodes"] if n["type"] == "EvalMetadataLogger"]
        self.assertEqual(len(logger_nodes), 1)
        logger_node = logger_nodes[0]
        self.assertEqual(logger_node["id"], 27)
        in_link = links_by_id[logger_node["inputs"][0]["link"]]
        self.assertEqual(nodes_by_id[in_link[1]]["type"], "VAEDecode")
        out_link_ids = logger_node["outputs"][0]["links"]
        self.assertEqual(len(out_link_ids), 1)
        out_link = links_by_id[out_link_ids[0]]
        self.assertEqual(nodes_by_id[out_link[3]]["type"], "SaveImage")

        # Verify decoupled LoRA weights and Stage-2 low-denoise refine
        lora_nodes = [n for n in ui["nodes"] if n["type"] == "LoraLoader"]
        self.assertEqual(len(lora_nodes), 2)
        self.assertAlmostEqual(lora_nodes[0]["widgets_values"][1], 0.75)
        self.assertAlmostEqual(lora_nodes[0]["widgets_values"][2], 0.55)
        self.assertAlmostEqual(lora_nodes[1]["widgets_values"][1], 0.72)
        self.assertAlmostEqual(lora_nodes[1]["widgets_values"][2], 0.50)

        stage2_sampler = nodes_by_id[25]
        self.assertEqual(stage2_sampler["type"], "KSampler")
        self.assertAlmostEqual(stage2_sampler["widgets_values"][-1], 0.34)

        # Verify exact topology parity with API-format workflow
        api_graph = load_workflow_template(WORKFLOW_PATH)
        self.assertEqual(len(api_graph), len(nodes_by_id))
        api_edges = set()
        for dst_str, api_node in api_graph.items():
            dst_id = int(dst_str)
            self.assertIn(dst_id, nodes_by_id)
            self.assertEqual(api_node["class_type"], nodes_by_id[dst_id]["type"])
            ui_input_slots = {
                inp["name"]: idx
                for idx, inp in enumerate(nodes_by_id[dst_id].get("inputs", []))
            }
            for input_name, val in api_node["inputs"].items():
                if (
                    isinstance(val, list)
                    and len(val) == 2
                    and isinstance(val[0], str)
                    and isinstance(val[1], int)
                ):
                    self.assertIn(input_name, ui_input_slots)
                    api_edges.add((int(val[0]), val[1], dst_id, ui_input_slots[input_name]))
        self.assertEqual(ui_edges, api_edges)


if __name__ == "__main__":
    unittest.main()
