"""ComfyUI custom node entrypoint for comfy-eval-bench."""

try:
    from .comfy_eval_nodes import (
        EvalMetadataLogger,
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
    )
except ImportError:
    from comfy_eval_nodes import (  # type: ignore
        EvalMetadataLogger,
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
    )

__all__ = [
    "EvalMetadataLogger",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
