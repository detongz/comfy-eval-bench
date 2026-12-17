"""API-format ComfyUI workflow loading, validation, and parameterized patching."""

import copy
import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple


class WorkflowError(ValueError):
    """Raised when an API-format ComfyUI workflow template or patch is invalid."""


def load_workflow_template(path: str) -> Dict[str, Dict[str, Any]]:
    """Load and validate an API-format ComfyUI workflow JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    validate_workflow_graph(data)
    return data


def validate_workflow_graph(graph: Any) -> None:
    """Validate that a workflow object conforms to ComfyUI API-format graph rules."""
    if not isinstance(graph, dict) or not graph:
        raise WorkflowError("Workflow template must be a non-empty JSON object keyed by node ID.")

    node_ids = set(str(k) for k in graph.keys())
    for node_id, node in graph.items():
        if not isinstance(node, dict):
            raise WorkflowError("Node '{}' must be a JSON object.".format(node_id))
        if not isinstance(node.get("class_type"), str) or not node["class_type"].strip():
            raise WorkflowError("Node '{}' is missing a valid 'class_type'.".format(node_id))
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            raise WorkflowError("Node '{}' is missing an 'inputs' dictionary.".format(node_id))

        for input_name, value in inputs.items():
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and isinstance(value[1], int)
            ):
                ref_id = value[0]
                if ref_id not in node_ids:
                    raise WorkflowError(
                        "Node '{}' input '{}' references missing node ID '{}'.".format(
                            node_id, input_name, ref_id
                        )
                    )


def find_node_ids_by_title(graph: Dict[str, Dict[str, Any]], title: str) -> List[str]:
    """Return node IDs whose `_meta.title` matches `title`."""
    matches: List[str] = []
    for node_id, node in graph.items():
        meta = node.get("_meta")
        if isinstance(meta, dict) and meta.get("title") == title:
            matches.append(node_id)
    return matches


def find_node_ids_by_class(graph: Dict[str, Dict[str, Any]], class_type: str) -> List[str]:
    """Return node IDs matching a ComfyUI `class_type`."""
    return [
        node_id
        for node_id, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == class_type
    ]


def resolve_selector(graph: Dict[str, Dict[str, Any]], selector: str) -> List[str]:
    """Resolve a node selector (`node_id`, `@title:Title`, or `@class:ClassType`)."""
    if selector.startswith("@title:"):
        title = selector[len("@title:") :]
        matches = find_node_ids_by_title(graph, title)
        if not matches:
            raise WorkflowError("No node found matching title '{}'.".format(title))
        return matches
    if selector.startswith("@class:"):
        class_type = selector[len("@class:") :]
        matches = find_node_ids_by_class(graph, class_type)
        if not matches:
            raise WorkflowError("No node found matching class_type '{}'.".format(class_type))
        return matches
    if selector not in graph:
        raise WorkflowError("No node found with ID '{}'.".format(selector))
    return [selector]


def apply_node_patches(
    graph: Dict[str, Dict[str, Any]],
    patches: Optional[Dict[str, Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Return a deep-copied workflow graph with node input patches applied."""
    patched = copy.deepcopy(graph)
    if not patches:
        return patched

    for selector, input_updates in patches.items():
        if not isinstance(input_updates, dict):
            raise WorkflowError(
                "Patch for selector '{}' must map input names to values.".format(selector)
            )
        target_ids = resolve_selector(patched, selector)
        for node_id in target_ids:
            inputs = patched[node_id].setdefault("inputs", {})
            for key, value in input_updates.items():
                inputs[key] = copy.deepcopy(value)

    validate_workflow_graph(patched)
    return patched


def apply_eval_parameters(
    graph: Dict[str, Dict[str, Any]],
    seed: int,
    case_patches: Optional[Dict[str, Dict[str, Any]]] = None,
    variant_patches: Optional[Dict[str, Dict[str, Any]]] = None,
    eval_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """Apply seed, case patches, variant patches, and EvalMetadataLogger updates.

    Returns ``(patched_graph, sha256_fingerprint)``.
    """
    working = copy.deepcopy(graph)

    # Set seed on every KSampler-family node and EvalMetadataLogger node first;
    # explicit case/variant patches can still override a specific node if needed.
    for node in working.values():
        class_type = node.get("class_type", "")
        inputs = node.get("inputs", {})
        if class_type in ("KSampler", "KSamplerAdvanced", "EvalMetadataLogger") and "seed" in inputs:
            inputs["seed"] = int(seed)
        elif class_type == "KSamplerAdvanced" and "noise_seed" in inputs:
            inputs["noise_seed"] = int(seed)

    working = apply_node_patches(working, case_patches)
    working = apply_node_patches(working, variant_patches)

    # Synchronize EvalMetadataLogger fields if the node exists in the template.
    if eval_metadata:
        logger_ids = find_node_ids_by_class(working, "EvalMetadataLogger")
        for node_id in logger_ids:
            inputs = working[node_id].setdefault("inputs", {})
            for key, value in eval_metadata.items():
                if value is not None:
                    inputs[key] = value

    validate_workflow_graph(working)
    canonical = json.dumps(working, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return working, fingerprint


def extract_eval_summary_fields(graph: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Extract key evaluation parameters from a patched workflow graph."""
    summary: Dict[str, Any] = {
        "base_model": "",
        "lora_model_weight": 0.0,
        "lora_clip_weight": 0.0,
        "primary_lora_name": "",
        "secondary_lora_name": "",
        "secondary_lora_model_weight": 0.0,
        "secondary_lora_clip_weight": 0.0,
        "controlnet_type": "none",
        "controlnet_strength": 0.0,
        "sampler": "",
        "scheduler": "",
        "steps": 0,
        "cfg": 0.0,
        "seed": 0,
    }

    ckpt_nodes = find_node_ids_by_class(graph, "CheckpointLoaderSimple")
    if ckpt_nodes:
        summary["base_model"] = str(graph[ckpt_nodes[0]]["inputs"].get("ckpt_name", ""))

    lora_nodes = find_node_ids_by_class(graph, "LoraLoader")
    if len(lora_nodes) >= 1:
        inp = graph[lora_nodes[0]]["inputs"]
        summary["primary_lora_name"] = str(inp.get("lora_name", ""))
        summary["lora_model_weight"] = float(inp.get("strength_model", 0.0))
        summary["lora_clip_weight"] = float(inp.get("strength_clip", 0.0))
    if len(lora_nodes) >= 2:
        inp = graph[lora_nodes[1]]["inputs"]
        summary["secondary_lora_name"] = str(inp.get("lora_name", ""))
        summary["secondary_lora_model_weight"] = float(inp.get("strength_model", 0.0))
        summary["secondary_lora_clip_weight"] = float(inp.get("strength_clip", 0.0))

    cn_apply_nodes = find_node_ids_by_class(graph, "ControlNetApplyAdvanced")
    if cn_apply_nodes:
        summary["controlnet_strength"] = float(
            graph[cn_apply_nodes[0]]["inputs"].get("strength", 0.0)
        )

    cn_loader_nodes = find_node_ids_by_class(graph, "ControlNetLoader")
    if cn_loader_nodes:
        cn_name = str(graph[cn_loader_nodes[0]]["inputs"].get("control_net_name", "")).lower()
        for kind in ("openpose", "depth", "canny", "lineart", "softedge"):
            if kind in cn_name:
                summary["controlnet_type"] = kind
                break

    sampler_nodes = find_node_ids_by_class(graph, "KSampler")
    if sampler_nodes:
        inp = graph[sampler_nodes[0]]["inputs"]
        summary["seed"] = int(inp.get("seed", 0))
        summary["steps"] = int(inp.get("steps", 0))
        summary["cfg"] = float(inp.get("cfg", 0.0))
        summary["sampler"] = str(inp.get("sampler_name", ""))
        summary["scheduler"] = str(inp.get("scheduler", ""))

    logger_nodes = find_node_ids_by_class(graph, "EvalMetadataLogger")
    if logger_nodes:
        inp = graph[logger_nodes[0]]["inputs"]
        for field in (
            "base_model",
            "controlnet_type",
            "sampler",
            "scheduler",
            "primary_lora_name",
            "secondary_lora_name",
        ):
            if inp.get(field):
                summary[field] = str(inp[field])
        for field in (
            "lora_model_weight",
            "lora_clip_weight",
            "secondary_lora_model_weight",
            "secondary_lora_clip_weight",
            "controlnet_strength",
            "cfg",
        ):
            if field in inp:
                summary[field] = float(inp[field])
        for field in ("steps", "seed"):
            if field in inp:
                summary[field] = int(inp[field])

    return summary
