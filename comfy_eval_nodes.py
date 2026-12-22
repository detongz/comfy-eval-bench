"""ComfyUI custom node for writing structured evaluation metadata sidecars.

Install this repository directly into ``ComfyUI/custom_nodes/comfy-eval-bench``.
The ``EvalMetadataLogger`` node passes the ``IMAGE`` payload through untouched
while writing a deterministic JSON sidecar file beside your output artifacts so
fixed-seed LoRA and ControlNet comparison runs stay traceable.

All GPU/VRAM telemetry via PyTorch is strictly optional and degrades cleanly
when executed in CPU-only or stdlib-only test environments.
"""

import json
import ntpath
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PATH_SPLIT_RE = re.compile(r"[/\\]+")


def _sanitize_token(value: str, fallback: str = "eval") -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", str(value or "").strip()).strip("._")
    return cleaned or fallback


def _is_within_root(real_root: str, real_target: str) -> bool:
    try:
        return os.path.commonpath([real_root, real_target]) == real_root
    except ValueError:
        return False


def _resolve_safe_output_dir(
    output_dir: str,
    base_output_dir: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve ``output_dir`` strictly as a relative subfolder under the output root.

    Rejects NUL bytes, absolute paths (POSIX, UNC, or Windows drive-letter),
    parent traversal (``..``), and symlinks that escape the output root.
    Returns ``(real_root, real_target)``.
    """
    raw_root = base_output_dir if base_output_dir is not None else _resolve_default_output_dir()
    real_root = os.path.realpath(raw_root)
    raw = str(output_dir or "").strip()

    if "\x00" in raw:
        raise ValueError("output_dir must not contain NUL bytes.")

    if not raw:
        return real_root, real_root

    if (
        os.path.isabs(raw)
        or raw.startswith(("/", "\\"))
        or bool(os.path.splitdrive(raw)[0])
        or bool(ntpath.splitdrive(raw)[0])
    ):
        raise ValueError(
            "output_dir must be a relative subfolder inside the output directory, got {!r}.".format(
                raw
            )
        )

    raw_parts = _PATH_SPLIT_RE.split(raw)
    if ".." in raw_parts:
        raise ValueError(
            "output_dir must not contain parent directory traversal ('..'), got {!r}.".format(
                raw
            )
        )

    parts = [part for part in raw_parts if part and part != "."]
    candidate = os.path.join(real_root, *parts) if parts else real_root
    real_target = os.path.realpath(candidate)

    if not _is_within_root(real_root, real_target):
        raise ValueError(
            "output_dir must stay within the output directory, got {!r}.".format(raw)
        )

    return real_root, real_target


def _validate_sidecar_path(
    real_root: str,
    target_dir: str,
    sidecar_filename: str,
) -> str:
    """Validate that the final sidecar file path resolves strictly inside ``real_root``."""
    if (
        not sidecar_filename
        or sidecar_filename in (".", "..")
        or "\x00" in sidecar_filename
        or "/" in sidecar_filename
        or "\\" in sidecar_filename
        or os.path.basename(sidecar_filename) != sidecar_filename
    ):
        raise ValueError("Invalid sidecar filename {!r}.".format(sidecar_filename))

    real_sidecar = os.path.realpath(os.path.join(target_dir, sidecar_filename))
    if not _is_within_root(real_root, real_sidecar) or real_sidecar == real_root:
        raise ValueError(
            "Sidecar path escapes the output directory: {!r}.".format(sidecar_filename)
        )
    return real_sidecar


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


def write_eval_metadata_sidecar(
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
    base_output_dir: Optional[str] = None,
) -> Tuple[Any, str, str]:
    """Validate target paths and write a structured ``.eval.json`` sidecar."""
    real_root, target_dir = _resolve_safe_output_dir(
        output_dir,
        base_output_dir=base_output_dir,
    )
    prefix = _sanitize_token(filename_prefix, fallback="eval_sample")
    sidecar_filename = "{}_seed{}.eval.json".format(prefix, int(seed))
    # Validate before creating directories to avoid side effects on rejected paths.
    sidecar_path = _validate_sidecar_path(real_root, target_dir, sidecar_filename)

    os.makedirs(target_dir, exist_ok=True)
    real_target = os.path.realpath(target_dir)
    if not _is_within_root(real_root, real_target):
        raise ValueError("output_dir escapes the output directory after creation.")
    sidecar_path = _validate_sidecar_path(real_root, real_target, sidecar_filename)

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

    metadata_json = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    with open(sidecar_path, "w", encoding="utf-8") as handle:
        handle.write(metadata_json + "\n")

    return (image, sidecar_path, metadata_json)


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
        return write_eval_metadata_sidecar(
            image=image,
            output_dir=output_dir,
            filename_prefix=filename_prefix,
            seed=seed,
            base_model=base_model,
            lora_model_weight=lora_model_weight,
            lora_clip_weight=lora_clip_weight,
            controlnet_type=controlnet_type,
            controlnet_strength=controlnet_strength,
            sampler=sampler,
            scheduler=scheduler,
            steps=steps,
            cfg=cfg,
            latency_ms=latency_ms,
            primary_lora_name=primary_lora_name,
            secondary_lora_name=secondary_lora_name,
            secondary_lora_model_weight=secondary_lora_model_weight,
            secondary_lora_clip_weight=secondary_lora_clip_weight,
            variant_id=variant_id,
            case_id=case_id,
            category=category,
            notes=notes,
            base_output_dir=None,
        )


NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "EvalMetadataLogger": EvalMetadataLogger,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "EvalMetadataLogger": "Eval Metadata Logger (comfy-eval-bench)",
}
