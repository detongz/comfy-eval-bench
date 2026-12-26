# comfy-eval-bench

[![CI](https://github.com/detongz/comfy-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/detongz/comfy-eval-bench/actions/workflows/ci.yml)
[![Release v0.2.0](https://img.shields.io/badge/Release-v0.2.0-059669.svg)](https://github.com/detongz/comfy-eval-bench/releases/tag/v0.2.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB.svg)](pyproject.toml)

A zero-dependency Python 3.8+ evaluation toolkit and ComfyUI custom node for **fixed-seed LoRA & ControlNet regression testing** and **local pairwise A/B blind review**.

For a storyboard, compare the same seeds, pick frames without seeing the workflow names, then export the votes and timings. [Trace a winning frame](#which-frame-won-the-blind-review) back to its file and seed.

**Turning five selected frames into video?** [Check how many retakes fit your budget](https://detongz.github.io/video-api-cost-calculator/?models=dreamina-seedance-2-5-260628&tiers=720p_no_ref&sec=5&clips=5&utm_source=github&utm_medium=readme&utm_campaign=comfy_keyframe_review&utm_content=budget_check#approved-cost). The example starts with one five-second Seedance 2.5 take per frame at 720p, without a reference video. Set the clip count to 10 to try two takes per frame. The calculator uses list rates and needs no images or API key.

**Out of plan credits?** [See whether $35 covers ten 1080p takes and two retakes](https://detongz.github.io/video-api-cost-calculator/?example=overage35&utm_source=github&utm_medium=readme&utm_campaign=comfy_keyframe_review&utm_content=overage_1080p#approved-cost). The example uses five-second, text-only Seedance 2.5 generations at an assumed 243,000 tokens each. For image-guided work, replace that estimate with your measured usage. The calculator includes an optional HopBase referral link.

## Pipeline Architecture

![comfy-eval-bench Pipeline Architecture](docs/assets/pipeline-architecture.svg)

## Pairwise Blind Review Board Preview (CLI `--mock` Demo)

![Blind A/B Evaluation Board - Zero-GPU synthetic --mock CLI demo preview](docs/assets/blind-eval-board-preview.png)

> **Zero-GPU synthetic `--mock` CLI demo preview**: Captured directly from `blind_eval_board.html` generated via `python3 -m comfy_eval_bench run --mock` and `python3 -m comfy_eval_bench board`. Synthetic SVG placeholders verify the side-by-side blinded layout, 4-dimension rubric controls, `A / T / B / F` keyboard shortcuts, and zero variant-label leakage without requiring a live GPU backend.

## Key Components

1. **ComfyUI Custom Node (`comfy_eval_nodes.py` + `__init__.py` + `pyproject.toml`)**
   - Installable into `ComfyUI/custom_nodes/comfy-eval-bench` (ships with `[tool.comfy]` ComfyUI Registry / Manager metadata).
   - `EvalMetadataLogger` passes the `IMAGE` payload through untouched while writing a `.eval.json` sidecar inside ComfyUI's output directory (or a safe relative `output_dir` subfolder; absolute paths, `..` traversal, and escaping symlinks are rejected) with `seed`, `base_model`, decoupled `lora_model_weight` / `lora_clip_weight`, `controlnet_type`, `controlnet_strength`, `sampler`, `scheduler`, `steps`, `cfg`, `latency_ms`, and optional CUDA/MPS peak VRAM (gracefully degrading when `torch` or a GPU is unavailable).
2. **Headless Batch Matrix Runner (`python3 -m comfy_eval_bench run`)**
   - Parameterizes API-format ComfyUI workflows by node ID, `@title:<NodeTitle>`, or `@class:<ClassType>`.
   - Evaluates fixed-seed matrices across 4 structured categories: `single_portrait`, `dual_character_interaction`, `hand_pose`, and `local_inpaint`.
   - Supports crash-safe JSONL manifest resume (skips completed `(case_id, seed, variant_id)` items), retries, and timeouts.
   - Includes a `--mock` synthetic preview mode so the full pipeline and CI run cleanly with zero GPU hardware.
3. **Pairwise A/B Blind Review Board (`python3 -m comfy_eval_bench board`)**
   - Deterministically shuffles Left (`A`) vs Right (`B`) per `(case_id, seed)` using SHA-256 hashing.
   - Generates a single self-contained `blind_eval_board.html` (embedded base64 images, zero variant labels leaked in HTML/JS) plus a separate `blind_key.json`.
   - Keyboard-first review (`A` / `T` / `B` / `F` for `A Wins / Tie / B Wins / Both Fail`, `←` / `→` to navigate) across 4 rubric dimensions:
     - `Character Consistency`
     - `Face & Hand Quality`
     - `Prompt Adherence`
     - `Stray-Line Artifacts`
   - Exports votes to JSON or CSV with `localStorage` autosave.
4. **Vote & Latency Aggregator (`python3 -m comfy_eval_bench summarize`)**
   - Joins exported JSON/CSV votes with `blind_key.json` and `manifest.jsonl` to produce Markdown and JSON reports (overall win rates, per-category and per-dimension breakdowns, mean/P50/P95 latency, and optional peak VRAM).

## Installation (ComfyUI Registry / ComfyUI-Manager / Manual)

- **ComfyUI-Manager (Install via Git URL)**: Open ComfyUI-Manager → **Install via Git URL** → paste `https://github.com/detongz/comfy-eval-bench` → restart ComfyUI.
- **ComfyUI Registry Metadata**: [`pyproject.toml`](pyproject.toml) includes official `[tool.comfy]` registry metadata (`PublisherId = "detongz"`, `DisplayName = "Comfy Eval Bench"`).
- **Manual Custom Node Install**:
  ```bash
  cd /path/to/ComfyUI/custom_nodes
  git clone https://github.com/detongz/comfy-eval-bench.git
  ```
  Restart ComfyUI; **`Eval Metadata Logger (comfy-eval-bench)`** appears under `evaluation/comfy-eval-bench`.
- **Pre-packaged Workflow Assets (`v0.2.0`)**: Download both workflow JSONs directly from the [`v0.2.0` GitHub Release](https://github.com/detongz/comfy-eval-bench/releases/tag/v0.2.0).

## Quickstart (Zero-GPU `--mock` Demo)

Requires only Python 3.8+ standard library (no `pip install` required):

```bash
git clone https://github.com/detongz/comfy-eval-bench.git
cd comfy-eval-bench

# 1. Run the OpenPose vs Depth fixed-seed matrix in synthetic --mock mode
python3 -m comfy_eval_bench run \
  --matrix examples/matrix_openpose_vs_depth.json \
  --out-dir runs/mock_demo \
  --mock

# 2. Generate the self-contained pairwise blind-review board
python3 -m comfy_eval_bench board \
  --manifest runs/mock_demo/manifest.jsonl \
  --out-html runs/mock_demo/blind_eval_board.html

# 3. Open runs/mock_demo/blind_eval_board.html in your browser, vote, and export JSON or CSV.
# 4. Aggregate votes + runtime telemetry:
python3 -m comfy_eval_bench summarize \
  --votes runs/mock_demo/blind_eval_votes.json \
  --key runs/mock_demo/blind_key.json \
  --manifest runs/mock_demo/manifest.jsonl \
  --out-md runs/mock_demo/summary.md \
  --out-json runs/mock_demo/summary.json
```

### Sample `summarize` Output (Zero-GPU Synthetic `--mock` Demo Preview)

> **Notice**: The table below is captured directly from `python3 -m comfy_eval_bench summarize` using `--mock` synthetic runs and synthetic demo votes (`8 / 8` pairs matched). It demonstrates the report format only and does **not** represent live GPU model quality or hardware benchmarks.

```markdown
# Evaluation Summary: openpose_vs_depth_fixed_seed_v1

- **Mode**: `mock (synthetic)`
- **Votes matched**: 8 / 8 pairs
- **Notice**: Numbers below come from `--mock` synthetic samples and are for pipeline verification only.

## Overall Pairwise Win Rate & Latency

| Variant | Wins | Losses | Ties | Both Fail | Win Rate | Non-Loss Rate | Mean Latency | P95 Latency | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `depth_ctrl` | 5 | 1 | 1 | 1 | 62.5% | 75.0% | 1102.0 ms | 1171.0 ms | n/a |
| `openpose_ctrl` | 1 | 5 | 1 | 1 | 12.5% | 25.0% | 966.6 ms | 1022.7 ms | n/a |
```

## Quickstart (Live ComfyUI Server)

1. Install the custom node into `ComfyUI/custom_nodes/comfy-eval-bench` and restart ComfyUI.
2. Ensure your checkpoint, LoRA, ControlNet, and guide image filenames in your workflow/matrix exist in ComfyUI's `models/` and `input/` directories.
3. Run the matrix against your live server:
   ```bash
   python3 -m comfy_eval_bench run \
     --matrix examples/matrix_openpose_vs_depth.json \
     --out-dir runs/live_openpose_vs_depth \
     --server http://127.0.0.1:8188 \
     --timeout 300 \
     --retries 2
   ```
   Re-running the exact same command safely resumes from `manifest.jsonl` without re-generating already completed samples (pass `--force` to overwrite).

## Included Reference Workflows & Design Docs

Both reference workflows share identical 28-node, 40-edge topology (verified in `tests/test_workflow.py`): decoupled dual-character LoRA weights (`strength_model` `0.72–0.75` vs `strength_clip` `0.50–0.55`), regional mask isolation (`ConditioningSetArea` + `ConditioningSetMask`), switchable `ControlNetApplyAdvanced` (OpenPose / Depth), Stage-1 + Stage-2 low-denoise facial/hand refinement (`denoise=0.34`), and `EvalMetadataLogger`.

- **ComfyUI Web-UI Draggable Canvas Workflow**: [`workflows/dual_character_lora_controlnet_ui.json`](workflows/dual_character_lora_controlnet_ui.json) - LiteGraph `version: 0.4` format with 5 color-coded non-overlapping visual groups; drag and drop directly onto the ComfyUI web canvas.
- **ComfyUI API `/prompt` Workflow**: [`workflows/dual_character_lora_controlnet_eval.json`](workflows/dual_character_lora_controlnet_eval.json) - Parameterized API-format template consumed by `python3 -m comfy_eval_bench run`.
- **Example Experiment Matrix**: [`examples/matrix_openpose_vs_depth.json`](examples/matrix_openpose_vs_depth.json) - Ready-to-run fixed-seed matrix covering all four evaluation categories.
- **Engineering Design Notes**: [`docs/workflow-design.md`](docs/workflow-design.md) - Bilingual (English / 中文) notes on LoRA weight decoupling, regional mask isolation, OpenPose vs Depth trade-offs, and productionization (workflow versioning, async task lifecycle, resident base-model + LRU LoRA VRAM governance, and FP8/INT8 quantization).

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## Hybrid ComfyUI + Cloud Video API Quickstart (ComfyUI Video API Workflows)

### Which frame won the blind review?

A is always the left image and B is always the right. The variant behind A can change with each pair. After voting, each reviewer clicks **Export JSON**. Save one reviewer's `blind_eval_votes.json` beside `blind_key.json` from that exact run. Keep the key private until voting ends. A rerun can reuse pair IDs.

Run this from the repo root after the mock demo. It reads two local files and lists candidates. No upload or API key is needed.

```bash
python3 - <<'PY'
import json
from pathlib import Path

folder = Path("runs/mock_demo")

def read(name):
    raw = (folder / name).read_bytes()
    return json.loads(raw)

key = read("blind_key.json")
data = read("blind_eval_votes.json")
meta = key["meta"]
checks = ("experiment_name", "is_mock")
for k in checks:
    if data[k] != meta[k]:
        raise SystemExit("Wrong run")

pairs = {
    p["pair_id"]: p
    for p in key["pairs"]
}
sides = dict(A="left_image",
             B="right_image")
picks = set()
for v in data["votes"]:
    p = pairs[v["pair_id"]]
    case = p["case_id"]
    seed = p["seed"]
    vote = v["case_id"], v["seed"]
    if vote != (case, seed):
        raise SystemExit("Wrong pair")
    side = sides.get(v["overall"])
    if side:
        picks.add((*vote, p[side]))

if data["is_mock"]:
    print("Mock only")
else:
    print("Review before use")
for case, seed, path in sorted(picks):
    print(case, seed, folder / path)
PY
```

**Quick check.** In the demo, vote B on one pair and Tie on another, then export. With only those two votes, expect one path, the right image from the first pair. A tie, **Both Fail**, or an unreviewed pair contributes no path. Each win gives you a candidate for visual inspection. The demo SVGs are placeholders. Keep them local.

### Check the first frame and the first charge

For a real run, point `folder` to the directory with that run's manifest, key and votes. Choose one approved image you have permission to share. The board never submits it for you.

| HopBase model | Where the first frame goes |
| --- | --- |
| [Seedance 2.5](https://hop-base.com/en/docs/media/seedance) (e.g. `dreamina-seedance-2-5-260628`) | `content[]` image item with `role: "first_frame"` |
| [Kling 4.0](https://hop-base.com/en/docs/media/kling) (`kling-v4`) | `images[]` item with `usage: "first_frame"` |
| [Wan 3.0](https://hop-base.com/en/docs/media/bailian) (`wan3.0-video`) | `input.media[]` item with `type: "first_frame"` |

Seedance and Kling use `POST /v1/video/generate` and `GET /v1/video/tasks/{task_id}`. Seedance 2.5 bills by video tokens and Kling 4.0 by output seconds.

For Wan, use the DashScope route `POST /api/v1/services/aigc/video-generation/video-synthesis` and poll `GET /api/v1/tasks/{task_id}` from `https://api.hop-base.com` without appending `/v1` to the base.

**Seedance example.** A local path such as `runs/live/frame.png` won't work as a remote URL. For a PNG that meets the linked media requirements, put its base64 data inside `image_url.url`. Here's just the `content[]` item, with a placeholder.

```json
{
  "type": "image_url",
  "role": "first_frame",
  "image_url": {
    "url": "data:image/png;base64,..."
  }
}
```

1. Before any paid run, check model access, your key group's rate, the minimum top-up, fees and credited balance. A completed take can cost money even if the editor rejects it.
2. When `POST /v1/video/generate` returns, save Seedance's `task.id` with the run, case, seed and chosen file. After a timeout, poll that same ID with `GET /v1/video/tasks/{task_id}`. If you got no ID, inspect `GET /v1/video/tasks` and reconcile before resubmitting. On a shared account, even a single new task could belong to a teammate.
3. Match the final [task response](https://hop-base.com/en/docs/api-reference/video-task) to Usage. Use the top-level `usage.cost_usd` as the final USD amount. Three polls of the same task count once. Leave missing costs pending. Track an intentional second take under its own ID.

**Optional cloud step.** [Create a HopBase account](https://api.hop-base.com/login?tab=register&inv=d8cb8ays&utm_source=github&utm_medium=readme&utm_campaign=comfy_keyframe_review&utm_content=first_frame). On Create account, enter your email and the six-digit verification code. Review the terms and check the box if you agree, then select Next. These are partner links. I may earn a commission on qualifying purchases at no extra cost to you.

[Backup registration link](https://api.hop-base.com/login?tab=register&inv=d8cb8ays) (same referral code, no campaign tags).

## Open-Source Gateway & Video Developer Toolkit

| Repo | Purpose |
| --- | --- |
| [**comfy-eval-bench**](https://github.com/detongz/comfy-eval-bench) | ComfyUI custom node, fixed-seed LoRA/ControlNet batch runner & pairwise blind-review board |
| [**video-api-arena**](https://github.com/detongz/video-api-arena) ([Live App](https://detongz.github.io/video-api-arena/)) | Side-by-side spec, cost & payload comparator + BYOK blind A/B runner |
| [**video-api-cost-calculator**](https://github.com/detongz/video-api-cost-calculator) ([Live App](https://detongz.github.io/video-api-cost-calculator/)) | Interactive AI Video API cost calculator & zero-dep Python CLI |
| [**hopbase-api-skill**](https://github.com/detongz/hopbase-api-skill) | Installable `SKILL.md` + portable `plugin.json` for Claude Code, Codex CLI, Cursor & OpenCode |
| [**llm-gateway-429-bench**](https://github.com/detongz/llm-gateway-429-bench) | Zero-dep CLI to verify LLM gateway TTFT, SSE streaming & 429 failover |

Also see [**comfy-gpu-worker**](https://github.com/detongz/comfy-gpu-worker) for VRAM-aware ComfyUI GPU worker pool scheduling & LRU LoRA affinity routing.

## Scope & Transparency Note

- This repository ships with a `--mock` synthetic SVG generator so anyone (and GitHub Actions CI) can verify workflow patching, sidecar logging, deterministic blind shuffling, and report aggregation without a GPU.
- All outputs produced under `--mock` are explicitly marked as `MOCK SYNTHETIC SAMPLE` / `Zero-GPU synthetic --mock demo preview` in the rendered previews, sidecars, manifest, blind-review UI, and summary reports. This repository does **not** fabricate GPU benchmark numbers or live visual quality scores.

## License

[MIT](LICENSE) - Copyright (c) 2026 Detong Zhang
