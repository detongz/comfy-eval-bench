"""comfy-eval-bench: Fixed-seed ComfyUI workflow evaluation toolkit."""

__version__ = "0.2.0"

SUPPORTED_CATEGORIES = (
    "single_portrait",
    "dual_character_interaction",
    "hand_pose",
    "local_inpaint",
)

EVAL_DIMENSIONS = (
    ("character_consistency", "Character Consistency"),
    ("face_hand_quality", "Face & Hand Quality"),
    ("prompt_adherence", "Prompt Adherence"),
    ("stray_line_artifacts", "Stray-Line Artifacts"),
)

__all__ = [
    "__version__",
    "SUPPORTED_CATEGORIES",
    "EVAL_DIMENSIONS",
]
