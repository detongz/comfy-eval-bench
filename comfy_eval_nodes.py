"""ComfyUI custom node for writing structured evaluation metadata sidecars.

Install this repository directly into ``ComfyUI/custom_nodes/comfy-eval-bench``.
The ``EvalMetadataLogger`` node passes the ``IMAGE`` payload through untouched
while writing a deterministic JSON sidecar file beside your output artifacts so
fixed-seed LoRA and ControlNet comparison runs stay traceable.

All GPU/VRAM telemetry via PyTorch is strictly optional and degrades cleanly
when executed in CPU-only or stdlib-only test environments.
"""

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_token(value: str, fallback: str = "eval") -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", str(value or "").strip()).strip("._")
    return cleaned or fallback


def collect_vram_metrics() -> Dict[str, Optional[Any]]:
    """Collect optional CUDA or Apple MPS VRAM metrics without hard dependencies."""
    metrics: Dict[str, Optional[Any]] = {
        "device_backend": None,
        "peak_vram_mb": None,
        "allocated_vram_mb": None,
    }
    try:
        import torch  # type: ignore
    except ImportError:
        return metrics

    try:
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            metrics["device_backend"] = "cuda"
            peak_bytes = torch.cuda.max_memory_allocated()
            alloc_bytes = torch.cuda.memory_allocated()
            metrics["peak_vram_mb"] = round(float(peak_bytes) / (1024.0 * 1024.0), 2)
            metrics["allocated_vram_mb"] = round(float(alloc_bytes) / (1024.0 * 1024.0), 2)
            return metrics
    except Exception:
        return metrics

    try:
        mps = getattr(torch, "mps", None)
        backends = getattr(torch, "backends", None)
        mps_backend = getattr(backends, "mps", None) if backends is not None else None
        if mps is not None and mps_backend is not None and mps_backend.is_available():
            metrics["device_backend"] = "mps"
            if hasattr(mps, "driver_allocated_memory"):
                peak_bytes = mps.driver_allocated_memory()
                metrics["peak_vram_mb"] = round(float(peak_bytes) / (1024.0 * 1024.0), 2)
            if hasattr(mps, "current_allocated_memory"):
                alloc_bytes = mps.current_allocated_memory()
                metrics["allocated_vram_mb"] = round(float(alloc_bytes) / (1024.0 * 1024.0), 2)
    except Exception:
        return metrics

    return metrics


def _resolve_default_output_dir() -> str:
    """Resolve ComfyUI's output directory if running inside ComfyUI, else ./output."""
    try:
        import folder_paths  # type: ignore

        if hasattr(folder_paths, "get_output_directory"):
            return str(folder_paths.get_output_directory())
    except ImportError:
        pass
    return os.path.abspath("output")


def _extract_image_shape(image: Any) -> Optional[Dict[str, int]]:
    """Best-effort shape inspection for ComfyUI IMAGE tensors [B, H, W, C]."""
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) >= 3:
        try:
            if len(shape) == 4:
                return {
                    "batch": int(shape[0]),
                    "height": int(shape[1]),
                    "width": int(shape[2]),
                    "channels": int(shape[3]),
                }
            return {
                "batch": 1,
                "height": int(shape[0]),
                "width": int(shape[1]),
                "channels": int(shape[2]),
            }
        except Exception:
            return None
    return None


class EvalMetadataLogger:
    """Pass-through ComfyUI node that writes a structured JSON sidecar per generation."""

    CATEGORY = "evaluation/comfy-eval-bench"
    FUNCTION = "log_metadata"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "sidecar_path", "metadata_json")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "output_dir": ("STRING", {"default": "", "multiline": False}),
                "filename_prefix": ("STRING", {"default": "eval_sample", "multiline": False}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "base_model": ("STRING", {"default": "sdxl_base_1.0.safetensors", "multiline": False}),
                "lora_model_weight": ("FLOAT", {"default": 0.75, "min": -2.0, "max": 2.0, "step": 0.05}),
                "lora_clip_weight": ("FLOAT", {"default": 0.60, "min": -2.0, "max": 2.0, "step": 0.05}),
                "controlnet_type": (["none", "openpose", "depth", "canny", "lineart", "softedge"], {"default": "openpose"}),
                "controlnet_strength": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 2.0, "step": 0.05}),
                "sampler": ("STRING", {"default": "dpmpp_2m_sde", "multiline": False}),
                "scheduler": ("STRING", {"default": "karras", "multiline": False}),
                "steps": ("INT", {"default": 28, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 6.5, "min": 1.0, "max": 30.0, "step": 0.1}),
                "latency_ms": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600000.0, "step": 1.0}),
            },
            "optional": {
                "primary_lora_name": ("STRING", {"default": "", "multiline": False}),
                "secondary_lora_name": ("STRING", {"default": "", "multiline": False}),
                "secondary_lora_model_weight": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "secondary_lora_clip_weight": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "variant_id": ("STRING", {"default": "", "multiline": False}),
                "case_id": ("STRING", {"default": "", "multiline": False}),
                "category": ("STRING", {"default": "", "multiline": False}),
                "notes": ("STRING", {"default": "", "multiline": True}),
            },
        }

    def log_metadata(
        self,
        image: Any,
        output_dir: str,
        filename_prefix: str,
        seed: int,
        base_model: str,
        lora_model_weight: float,
        lora_clip_weight: float,
        controlnet_type: str,
        controlnet_strength: float,
        sampler: str,
        scheduler: str,
        steps: int,
        cfg: float,
        latency_ms: float,
        primary_lora_name: str = "",
        secondary_lora_name: str = "",
        secondary_lora_model_weight: float = 0.0,
        secondary_lora_clip_weight: float = 0.0,
        variant_id: str = "",
        case_id: str = "",
        category: str = "",
        notes: str = "",
    ) -> Tuple[Any, str, str]:
        target_dir = os.path.abspath(output_dir.strip()) if str(output_dir or "").strip() else _resolve_default_output_dir()
        os.makedirs(target_dir, exist_ok=True)

        prefix = _sanitize_token(filename_prefix, fallback="eval_sample")
        vram = collect_vram_metrics()
        image_shape = _extract_image_shape(image)

        payload: Dict[str, Any] = {
            "schema_version": "1.0",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "case_id": str(case_id or ""),
            "category": str(category or ""),
            "variant_id": str(variant_id or ""),
            "seed": int(seed),
            "base_model": str(base_model),
            "primary_lora": {
                "name": str(primary_lora_name or ""),
                "model_weight": round(float(lora_model_weight), 4),
                "clip_weight": round(float(lora_clip_weight), 4),
            },
            "secondary_lora": {
                "name": str(secondary_lora_name or ""),
                "model_weight": round(float(secondary_lora_model_weight), 4),
                "clip_weight": round(float(secondary_lora_clip_weight), 4),
            },
            "lora_model_weight": round(float(lora_model_weight), 4),
            "lora_clip_weight": round(float(lora_clip_weight), 4),
            "controlnet_type": str(controlnet_type),
            "controlnet_strength": round(float(controlnet_strength), 4),
            "sampler": str(sampler),
            "scheduler": str(scheduler),
            "steps": int(steps),
            "cfg": round(float(cfg), 4),
            "latency_ms": round(float(latency_ms), 2),
            "vram": vram,
            "image_shape": image_shape,
            "notes": str(notes or ""),
        }

        sidecar_filename = "{}_seed{}.eval.json".format(prefix, int(seed))
        sidecar_path = os.path.join(target_dir, sidecar_filename)
        metadata_json = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)

        with open(sidecar_path, "w", encoding="utf-8") as handle:
            handle.write(metadata_json + "\n")

        return (image, sidecar_path, metadata_json)


NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "EvalMetadataLogger": EvalMetadataLogger,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "EvalMetadataLogger": "Eval Metadata Logger (comfy-eval-bench)",
}
