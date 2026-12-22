"""Headless ComfyUI API batch matrix runner with idempotent resume and --mock mode."""

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from comfy_eval_bench import SUPPORTED_CATEGORIES
from comfy_eval_bench.workflow import (
    apply_eval_parameters,
    extract_eval_summary_fields,
    load_workflow_template,
)
from comfy_eval_nodes import collect_vram_metrics, write_eval_metadata_sidecar


class ComfyAPIError(RuntimeError):
    """Raised when a live ComfyUI HTTP API call fails or times out."""


class ComfyAPIClient:
    """Minimal stdlib HTTP client for ComfyUI's /prompt, /history, and /view endpoints."""

    def __init__(self, server_url: str, request_timeout: float = 30.0) -> None:
        self.server_url = server_url.rstrip("/")
        self.request_timeout = float(request_timeout)

    def queue_prompt(self, workflow_graph: Dict[str, Any], client_id: str) -> str:
        url = "{}/prompt".format(self.server_url)
        payload = json.dumps({"prompt": workflow_graph, "client_id": client_id}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ComfyAPIError("Failed to POST /prompt: {}".format(exc)) from exc

        prompt_id = body.get("prompt_id")
        if not prompt_id:
            raise ComfyAPIError("ComfyUI /prompt response missing 'prompt_id': {}".format(body))
        return str(prompt_id)

    def wait_for_history(
        self,
        prompt_id: str,
        timeout_sec: float = 300.0,
        poll_interval_sec: float = 1.5,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + float(timeout_sec)
        url = "{}/history/{}".format(self.server_url, urllib.parse.quote(prompt_id))

        while True:
            try:
                with urllib.request.urlopen(url, timeout=self.request_timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, OSError, ValueError) as exc:
                raise ComfyAPIError("Failed to poll /history/{}: {}".format(prompt_id, exc)) from exc

            entry = payload.get(prompt_id)
            if isinstance(entry, dict):
                status = entry.get("status", {})
                status_str = status.get("status_str") if isinstance(status, dict) else None
                if status_str == "error":
                    raise ComfyAPIError(
                        "ComfyUI execution failed for prompt_id {}: {}".format(prompt_id, status)
                    )
                if entry.get("outputs") or (isinstance(status, dict) and status.get("completed")):
                    return entry

            if time.monotonic() >= deadline:
                raise ComfyAPIError(
                    "Timed out after {}s waiting for prompt_id {}".format(timeout_sec, prompt_id)
                )
            time.sleep(poll_interval_sec)

    def download_image(
        self,
        filename: str,
        subfolder: str = "",
        folder_type: str = "output",
    ) -> bytes:
        params = urllib.parse.urlencode(
            {"filename": filename, "subfolder": subfolder, "type": folder_type}
        )
        url = "{}/view?{}".format(self.server_url, params)
        try:
            with urllib.request.urlopen(url, timeout=self.request_timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, OSError) as exc:
            raise ComfyAPIError("Failed to fetch /view for {}: {}".format(filename, exc)) from exc


def _extract_first_output_image(history_entry: Dict[str, Any]) -> Dict[str, str]:
    outputs = history_entry.get("outputs", {})
    if isinstance(outputs, dict):
        for node_out in outputs.values():
            if not isinstance(node_out, dict):
                continue
            images = node_out.get("images")
            if isinstance(images, list) and images:
                first = images[0]
                if isinstance(first, dict) and first.get("filename"):
                    return {
                        "filename": str(first["filename"]),
                        "subfolder": str(first.get("subfolder", "")),
                        "type": str(first.get("type", "output")),
                    }
    raise ComfyAPIError("No output image found in ComfyUI history payload.")


def _deterministic_unit_float(token: str) -> float:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:4], "big")
    return float(raw) / float(0xFFFFFFFF)


def render_mock_svg(
    case_id: str,
    category: str,
    seed: int,
    params: Dict[str, Any],
    fingerprint: str,
) -> str:
    """Render a clean synthetic SVG preview without leaking variant identifiers.

    The graphic encodes subtle, deterministic geometric variations driven by
    ``category``, ``seed``, and workflow parameters (ControlNet type/strength
    and LoRA weights) so pairwise blind-review workflows can be tested end-to-end
    in zero-GPU CI environments while clearly labeling the sample as synthetic.
    """
    ctrl_type = str(params.get("controlnet_type", "none"))
    ctrl_strength = float(params.get("controlnet_strength", 0.7))
    lora_w = float(params.get("lora_model_weight", 0.75))

    hue_base = int(_deterministic_unit_float("hue:{}:{}".format(case_id, seed)) * 360)
    hue_accent = (hue_base + 145) % 360
    jitter = (_deterministic_unit_float("jit:{}:{}".format(seed, fingerprint)) - 0.5) * 14.0

    # Subtle geometric differences between conditioning styles without printing labels.
    pose_offset = (1.0 - min(max(ctrl_strength, 0.0), 1.2)) * 12.0
    depth_shade = 0.24 if ctrl_type == "depth" else 0.12
    stray_count = 1 if ctrl_type == "depth" and lora_w <= 0.8 else 3
    if ctrl_type == "openpose":
        stray_count = 2 if lora_w <= 0.8 else 4

    bg_top = "hsl({}, 28%, 14%)".format(hue_base)
    bg_bot = "hsl({}, 24%, 22%)".format((hue_base + 25) % 360)
    fig_a_fill = "hsl({}, 52%, 62%)".format(hue_base)
    fig_b_fill = "hsl({}, 52%, 60%)".format(hue_accent)

    elements: List[str] = []
    if category == "dual_character_interaction":
        # Two distinct character silhouettes with regional separation and interaction arm.
        ax = 165.0 + jitter * 0.4
        bx = 345.0 - jitter * 0.4
        elements.append(
            '<rect x="36" y="76" width="212" height="360" rx="14" fill="hsl({},40%,30%)" fill-opacity="{:.2f}" stroke="rgba(255,255,255,0.12)" stroke-dasharray="6 4"/>'.format(
                hue_base, depth_shade
            )
        )
        elements.append(
            '<rect x="264" y="76" width="212" height="360" rx="14" fill="hsl({},40%,30%)" fill-opacity="{:.2f}" stroke="rgba(255,255,255,0.12)" stroke-dasharray="6 4"/>'.format(
                hue_accent, depth_shade
            )
        )
        # Character A
        elements.append('<circle cx="{:.1f}" cy="175" r="42" fill="{}"/>'.format(ax, fig_a_fill))
        elements.append(
            '<path d="M {:.1f} 225 C {:.1f} 225, {:.1f} 310, {:.1f} 395 L {:.1f} 395 C {:.1f} 310, {:.1f} 225, {:.1f} 225 Z" fill="{}" fill-opacity="0.88"/>'.format(
                ax - 44, ax - 54, ax - 50, ax - 38, ax + 38, ax + 50, ax + 54, ax + 44, fig_a_fill
            )
        )
        # Character B
        elements.append('<circle cx="{:.1f}" cy="182" r="40" fill="{}"/>'.format(bx, fig_b_fill))
        elements.append(
            '<path d="M {:.1f} 230 C {:.1f} 230, {:.1f} 315, {:.1f} 395 L {:.1f} 395 C {:.1f} 315, {:.1f} 230, {:.1f} 230 Z" fill="{}" fill-opacity="0.88"/>'.format(
                bx - 42, bx - 50, bx - 46, bx - 36, bx + 36, bx + 46, bx + 50, bx + 42, fig_b_fill
            )
        )
        # Connecting gesture vector
        elements.append(
            '<line x1="{:.1f}" y1="265" x2="{:.1f}" y2="{:.1f}" stroke="#f8fafc" stroke-width="5" stroke-linecap="round"/>'.format(
                ax + 34, bx - 34, 258.0 + pose_offset * 0.5
            )
        )
    elif category == "hand_pose":
        cx = 256.0 + jitter * 0.5
        elements.append(
            '<rect x="196" y="255" width="120" height="145" rx="34" fill="{}" fill-opacity="0.9"/>'.format(
                fig_a_fill
            )
        )
        for idx in range(5):
            fx = 198.0 + idx * 28.0
            fy = 148.0 + abs(idx - 2) * 14.0 + (pose_offset * 0.6 if idx in (0, 4) else 0.0)
            elements.append(
                '<line x1="{:.1f}" y1="268" x2="{:.1f}" y2="{:.1f}" stroke="#f1f5f9" stroke-width="14" stroke-linecap="round"/>'.format(
                    fx, fx + (idx - 2) * 4.0, fy
                )
            )
        elements.append(
            '<circle cx="{:.1f}" cy="315" r="24" fill="rgba(15,23,42,0.32)"/>'.format(cx)
        )
    elif category == "local_inpaint":
        elements.append('<circle cx="256" cy="240" r="118" fill="{}" fill-opacity="0.82"/>'.format(fig_a_fill))
        elements.append(
            '<rect x="168" y="152" width="176" height="176" rx="18" fill="none" stroke="#38bdf8" stroke-width="3" stroke-dasharray="8 5"/>'
        )
        # Facial feature landmarks inside inpaint crop
        elements.append('<circle cx="222" cy="222" r="10" fill="#0f172a"/>')
        elements.append('<circle cx="290" cy="222" r="10" fill="#0f172a"/>')
        elements.append(
            '<path d="M 226 {:.1f} Q 256 {:.1f} 286 {:.1f}" fill="none" stroke="#0f172a" stroke-width="6" stroke-linecap="round"/>'.format(
                274.0 + pose_offset * 0.25, 294.0, 274.0 + pose_offset * 0.25
            )
        )
    else:
        # single_portrait
        cx = 256.0 + jitter * 0.35
        elements.append('<circle cx="{:.1f}" cy="196" r="68" fill="{}"/>'.format(cx, fig_a_fill))
        elements.append(
            '<path d="M {:.1f} 276 C {:.1f} 276, {:.1f} 360, {:.1f} 432 L {:.1f} 432 C {:.1f} 360, {:.1f} 276, {:.1f} 276 Z" fill="{}" fill-opacity="0.88"/>'.format(
                cx - 78, cx - 104, cx - 96, cx - 84, cx + 84, cx + 96, cx + 104, cx + 78, fig_a_fill
            )
        )
        elements.append('<circle cx="{:.1f}" cy="188" r="7" fill="#0f172a"/>'.format(cx - 22))
        elements.append('<circle cx="{:.1f}" cy="188" r="7" fill="#0f172a"/>'.format(cx + 22))
        elements.append(
            '<path d="M {:.1f} 222 Q {:.1f} 236 {:.1f} 222" fill="none" stroke="#0f172a" stroke-width="5" stroke-linecap="round"/>'.format(
                cx - 18, cx, cx + 18
            )
        )

    # Subtle deterministic stray lines to make the artifact rubric inspectable in mock demos.
    for idx in range(stray_count):
        rx = 72.0 + _deterministic_unit_float("sx:{}:{}:{}".format(seed, fingerprint, idx)) * 360.0
        ry = 95.0 + _deterministic_unit_float("sy:{}:{}:{}".format(seed, fingerprint, idx)) * 310.0
        dx = 18.0 + idx * 7.0
        elements.append(
            '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="rgba(248,250,252,0.22)" stroke-width="1.5"/>'.format(
                rx, ry, rx + dx, ry - 9.0
            )
        )

    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">',
        "  <defs>",
        '    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="{}"/>'.format(bg_top),
        '      <stop offset="100%" stop-color="{}"/>'.format(bg_bot),
        "    </linearGradient>",
        "  </defs>",
        '  <rect width="512" height="512" fill="url(#bg)"/>',
        '  <rect x="14" y="14" width="484" height="484" rx="16" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="2"/>',
    ]
    svg_lines.extend("  " + el for el in elements)
    svg_lines.extend(
        [
            '  <rect x="24" y="24" width="232" height="28" rx="6" fill="rgba(15,23,42,0.78)"/>',
            '  <text x="36" y="43" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" fill="#fbbf24">MOCK SYNTHETIC SAMPLE</text>',
            '  <rect x="24" y="458" width="464" height="30" rx="6" fill="rgba(15,23,42,0.72)"/>',
            '  <text x="36" y="477" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" fill="#cbd5e1">case={} | cat={} | seed={}</text>'.format(
                case_id, category, seed
            ),
            "</svg>",
        ]
    )
    return "\n".join(svg_lines) + "\n"


def load_manifest(manifest_path: str) -> List[Dict[str, Any]]:
    """Read all JSONL records from a run manifest."""
    if not os.path.exists(manifest_path):
        return []
    records: List[Dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def _append_manifest_record(manifest_path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _completed_keys(records: Sequence[Dict[str, Any]], out_dir: str) -> Set[Tuple[str, int, str]]:
    done: Set[Tuple[str, int, str]] = set()
    for rec in records:
        if rec.get("status") != "succeeded":
            continue
        image_rel = rec.get("image_path")
        if not image_rel:
            continue
        abs_img = image_rel if os.path.isabs(image_rel) else os.path.join(out_dir, image_rel)
        if os.path.exists(abs_img):
            done.add((str(rec["case_id"]), int(rec["seed"]), str(rec["variant_id"])))
    return done


def load_matrix_config(matrix_path: str) -> Dict[str, Any]:
    with open(matrix_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Matrix config must be a JSON object.")
    if not config.get("variants") or not isinstance(config["variants"], list):
        raise ValueError("Matrix config must define a non-empty 'variants' list.")
    if not config.get("cases") or not isinstance(config["cases"], list):
        raise ValueError("Matrix config must define a non-empty 'cases' list.")
    return config


def run_matrix(
    matrix_path: str,
    out_dir: str,
    workflow_override: Optional[str] = None,
    server_url: str = "http://127.0.0.1:8188",
    mock: bool = False,
    force: bool = False,
    timeout_sec: float = 300.0,
    max_retries: int = 2,
    categories_filter: Optional[Sequence[str]] = None,
    poll_interval_sec: float = 1.5,
) -> Dict[str, Any]:
    """Execute a fixed-seed evaluation matrix against ComfyUI or in --mock mode."""
    config = load_matrix_config(matrix_path)
    matrix_dir = os.path.dirname(os.path.abspath(matrix_path))

    wf_path = workflow_override or config.get("workflow_template")
    if not wf_path:
        raise ValueError("Workflow template path must be provided in matrix config or --workflow.")
    if not os.path.isabs(wf_path):
        candidate_rel_matrix = os.path.normpath(os.path.join(matrix_dir, wf_path))
        wf_path = candidate_rel_matrix if os.path.exists(candidate_rel_matrix) else os.path.abspath(wf_path)

    template = load_workflow_template(wf_path)
    out_dir_abs = os.path.abspath(out_dir)
    images_dir = os.path.join(out_dir_abs, "images")
    sidecars_dir = os.path.join(out_dir_abs, "sidecars")
    workflows_dir = os.path.join(out_dir_abs, "patched_workflows")
    for path in (out_dir_abs, images_dir, sidecars_dir, workflows_dir):
        os.makedirs(path, exist_ok=True)

    manifest_path = os.path.join(out_dir_abs, "manifest.jsonl")
    existing_records = load_manifest(manifest_path)
    already_done = set() if force else _completed_keys(existing_records, out_dir_abs)

    allowed_categories = set(categories_filter) if categories_filter else None
    variants: List[Dict[str, Any]] = config["variants"]
    cases: List[Dict[str, Any]] = config["cases"]
    default_seeds: List[int] = [int(s) for s in config.get("seeds", [1042])]

    client = None if mock else ComfyAPIClient(server_url=server_url)

    total_planned = 0
    succeeded = 0
    skipped_existing = 0
    failed = 0

    for case in cases:
        case_id = str(case["id"])
        category = str(case.get("category", "single_portrait"))
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                "Unsupported category '{}' for case '{}'. Expected one of: {}".format(
                    category, case_id, ", ".join(SUPPORTED_CATEGORIES)
                )
            )
        if allowed_categories is not None and category not in allowed_categories:
            continue

        case_seeds = [int(s) for s in case.get("seeds", default_seeds)]
        prompt_summary = str(case.get("prompt_summary", case_id))
        case_patches = case.get("patches", {})

        for seed in case_seeds:
            for variant in variants:
                variant_id = str(variant["id"])
                variant_patches = variant.get("patches", {})
                total_planned += 1

                key = (case_id, seed, variant_id)
                if key in already_done:
                    skipped_existing += 1
                    continue

                prefix = "{}_{}".format(case_id, variant_id)
                patched_graph, fingerprint = apply_eval_parameters(
                    graph=template,
                    seed=seed,
                    case_patches=case_patches,
                    variant_patches=variant_patches,
                    eval_metadata={
                        "output_dir": "comfy_eval_bench",
                        "filename_prefix": prefix,
                        "variant_id": variant_id,
                        "case_id": case_id,
                        "category": category,
                    },
                )
                params = extract_eval_summary_fields(patched_graph)

                patched_wf_rel = os.path.join(
                    "patched_workflows", "{}_seed{}.json".format(prefix, seed)
                )
                with open(os.path.join(out_dir_abs, patched_wf_rel), "w", encoding="utf-8") as handle:
                    json.dump(patched_graph, handle, indent=2, ensure_ascii=False, sort_keys=True)

                attempt = 0
                last_error: Optional[str] = None
                run_succeeded = False
                image_rel = ""
                sidecar_rel = ""
                latency_ms = 0.0
                vram_info: Dict[str, Any] = collect_vram_metrics()

                while attempt <= max_retries:
                    attempt += 1
                    started = time.monotonic()
                    try:
                        if mock:
                            svg_content = render_mock_svg(
                                case_id=case_id,
                                category=category,
                                seed=seed,
                                params=params,
                                fingerprint=fingerprint,
                            )
                            image_rel = os.path.join("images", "{}_seed{}.svg".format(prefix, seed))
                            image_abs = os.path.join(out_dir_abs, image_rel)
                            with open(image_abs, "w", encoding="utf-8") as handle:
                                handle.write(svg_content)

                            # Synthetic latency derived deterministically from steps/controlnet
                            # so summary tables remain reproducible in zero-GPU mock runs.
                            ctrl_factor = 1.12 if params.get("controlnet_type") == "depth" else 1.0
                            jitter_ms = _deterministic_unit_float(
                                "lat:{}:{}:{}".format(case_id, seed, variant_id)
                            ) * 180.0
                            latency_ms = round(
                                (float(params.get("steps") or 24) * 32.0 * ctrl_factor) + jitter_ms,
                                2,
                            )

                            _, sidecar_abs, _ = write_eval_metadata_sidecar(
                                image=None,
                                output_dir="sidecars",
                                filename_prefix=prefix,
                                seed=seed,
                                base_model=str(params.get("base_model", "")),
                                lora_model_weight=float(params.get("lora_model_weight", 0.0)),
                                lora_clip_weight=float(params.get("lora_clip_weight", 0.0)),
                                controlnet_type=str(params.get("controlnet_type", "none")),
                                controlnet_strength=float(params.get("controlnet_strength", 0.0)),
                                sampler=str(params.get("sampler", "")),
                                scheduler=str(params.get("scheduler", "")),
                                steps=int(params.get("steps", 0)),
                                cfg=float(params.get("cfg", 0.0)),
                                latency_ms=latency_ms,
                                primary_lora_name=str(params.get("primary_lora_name", "")),
                                secondary_lora_name=str(params.get("secondary_lora_name", "")),
                                secondary_lora_model_weight=float(
                                    params.get("secondary_lora_model_weight", 0.0)
                                ),
                                secondary_lora_clip_weight=float(
                                    params.get("secondary_lora_clip_weight", 0.0)
                                ),
                                variant_id=variant_id,
                                case_id=case_id,
                                category=category,
                                notes="MOCK SYNTHETIC SAMPLE (generated with --mock, no GPU/ComfyUI server)",
                                base_output_dir=out_dir_abs,
                            )
                            sidecar_rel = os.path.relpath(
                                sidecar_abs, os.path.realpath(out_dir_abs)
                            )
                            run_succeeded = True
                            break
                        else:
                            assert client is not None
                            client_id = "comfy-eval-bench-{}".format(uuid.uuid4().hex[:8])
                            prompt_id = client.queue_prompt(patched_graph, client_id=client_id)
                            history = client.wait_for_history(
                                prompt_id,
                                timeout_sec=timeout_sec,
                                poll_interval_sec=poll_interval_sec,
                            )
                            img_meta = _extract_first_output_image(history)
                            img_bytes = client.download_image(
                                filename=img_meta["filename"],
                                subfolder=img_meta["subfolder"],
                                folder_type=img_meta["type"],
                            )
                            ext = os.path.splitext(img_meta["filename"])[1] or ".png"
                            image_rel = os.path.join("images", "{}_seed{}{}".format(prefix, seed, ext))
                            image_abs = os.path.join(out_dir_abs, image_rel)
                            with open(image_abs, "wb") as handle:
                                handle.write(img_bytes)

                            latency_ms = round((time.monotonic() - started) * 1000.0, 2)
                            _, sidecar_abs, _ = write_eval_metadata_sidecar(
                                image=None,
                                output_dir="sidecars",
                                filename_prefix=prefix,
                                seed=seed,
                                base_model=str(params.get("base_model", "")),
                                lora_model_weight=float(params.get("lora_model_weight", 0.0)),
                                lora_clip_weight=float(params.get("lora_clip_weight", 0.0)),
                                controlnet_type=str(params.get("controlnet_type", "none")),
                                controlnet_strength=float(params.get("controlnet_strength", 0.0)),
                                sampler=str(params.get("sampler", "")),
                                scheduler=str(params.get("scheduler", "")),
                                steps=int(params.get("steps", 0)),
                                cfg=float(params.get("cfg", 0.0)),
                                latency_ms=latency_ms,
                                primary_lora_name=str(params.get("primary_lora_name", "")),
                                secondary_lora_name=str(params.get("secondary_lora_name", "")),
                                secondary_lora_model_weight=float(
                                    params.get("secondary_lora_model_weight", 0.0)
                                ),
                                secondary_lora_clip_weight=float(
                                    params.get("secondary_lora_clip_weight", 0.0)
                                ),
                                variant_id=variant_id,
                                case_id=case_id,
                                category=category,
                                notes="Live ComfyUI run prompt_id={}".format(prompt_id),
                                base_output_dir=out_dir_abs,
                            )
                            sidecar_rel = os.path.relpath(
                                sidecar_abs, os.path.realpath(out_dir_abs)
                            )
                            run_succeeded = True
                            break
                    except Exception as exc:
                        last_error = str(exc)
                        if attempt <= max_retries:
                            time.sleep(min(2.0 * attempt, 5.0))

                record: Dict[str, Any] = {
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "mode": "mock" if mock else "live",
                    "synthetic": bool(mock),
                    "experiment_name": str(config.get("experiment_name", "comfy-eval-matrix")),
                    "case_id": case_id,
                    "category": category,
                    "prompt_summary": prompt_summary,
                    "seed": seed,
                    "variant_id": variant_id,
                    "variant_label": str(variant.get("label", variant_id)),
                    "workflow_fingerprint": fingerprint,
                    "patched_workflow_path": patched_wf_rel,
                    "image_path": image_rel if run_succeeded else "",
                    "sidecar_path": sidecar_rel if run_succeeded else "",
                    "status": "succeeded" if run_succeeded else "failed",
                    "attempts": attempt,
                    "error": None if run_succeeded else last_error,
                    "latency_ms": latency_ms if run_succeeded else None,
                    "vram": vram_info,
                    "params": params,
                }
                _append_manifest_record(manifest_path, record)

                if run_succeeded:
                    succeeded += 1
                    already_done.add(key)
                else:
                    failed += 1

    return {
        "mode": "mock" if mock else "live",
        "out_dir": out_dir_abs,
        "manifest_path": manifest_path,
        "total_planned": total_planned,
        "succeeded": succeeded,
        "skipped_existing": skipped_existing,
        "failed": failed,
    }
