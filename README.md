# comfy-eval-bench

[![CI](https://github.com/detongz/comfy-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/detongz/comfy-eval-bench/actions/workflows/ci.yml)
[![Release v0.2.0](https://img.shields.io/badge/Release-v0.2.0-059669.svg)](https://github.com/detongz/comfy-eval-bench/releases/tag/v0.2.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB.svg)](pyproject.toml)

A zero-dependency Python 3.8+ evaluation toolkit and ComfyUI custom node for **fixed-seed LoRA & ControlNet regression testing** and **local pairwise A/B blind review**.

Built to solve a recurring production problem in AI visual pipelines (such as multi-character storyboard generation): replacing subjective "looks fine to me" eyeballing with repeatable fixed-seed experiment matrices, structured JSON sidecar logging, blinded human evaluation, and win-rate / latency reporting.

## Real Dual-Character & Wan 2.2 I2V Case Study

See the full engineering write-up with measured latency/VRAM telemetry and Round 1 -> Round 2 QA analysis in **[`docs/case-study-multi-ref-and-wan22.md`](docs/case-study-multi-ref-and-wan22.md)**.

| Canonical Dual-Character 120 BPM Loop | 2-Beat Pose-Locked Sway vs. `Wan 2.2 I2V` (5s) |
| :---: | :---: |
| <img src="docs/showcase/ai-mascot-sway/duo-canonical-sway.gif" alt="Dual-character canonical 120 BPM sway loop" width="280" /> | <img src="docs/showcase/ai-mascot-sway/wan22-i2v-comparison.jpg" alt="2-beat sway vs Wan 2.2 I2V 5-second comparison grid" width="520" /> |

| Round 1 Visual QA (Arm Mirror Desync & Cropped Feet on `duo-canonical_R`) | Round 2 QA Verified (`FLIP_DUO_INPLACE` + Pose Lock Fix) |
| :---: | :---: |
| <img src="docs/showcase/ai-mascot-sway/round1-qa-failure-analysis.jpg" alt="Round 1 visual QA failure analysis contact sheet" width="400" /> | <img src="docs/showcase/ai-mascot-sway/round2-qa-verified.jpg" alt="Round 2 visual QA verified contact sheet" width="400" /> |

- **Multi-reference character locking (`Qwen-Image 2.1` int8, `1024×1024`, `30–32 steps`, `cfg=4.5`)**: `15.4–32.1s/frame` latency, `18,920–21,560 MiB` peak VRAM across solo and dual-character poses.
- **Visual QA failure -> fix**: Round 1 caught arm mirror desync and cropped feet/skirt proportions on `duo-canonical_R`; Round 2 resolved both via `FLIP_DUO_INPLACE` per-character horizontal flip guidance + pose lock (`18.7s`, `18,944 MiB` peak VRAM).
- **Motion synthesis trade-off**: Deterministic `512×512` `20f @ 50ms` (`120 BPM`) pose-locked loop vs. `Wan 2.2 I2V` (`512×512`, `81f @ 16fps`, `84.0s`, `20,980 MiB` peak VRAM) with continuous hair & whale-tail secondary motion.

> **Showcase Media Attribution (Non-Commercial)**: Character sheets (`DeepSeek Whale Maid` & `Claude Ojou-sama`) © **ZipZipPipe** via `lmy414/ai-chan-sheets`, licensed under **CC BY-NC-SA 4.0 (Non-Commercial fan art showcase only; excluded from the MIT code license)**. See [`docs/showcase/ai-mascot-sway/ATTRIBUTION.md`](docs/showcase/ai-mascot-sway/ATTRIBUTION.md).

## Pipeline Architecture

![comfy-eval-bench Pipeline Architecture](docs/assets/pipeline-architecture.svg)

## Pairwise Blind Review Board Preview (CLI `--mock` Demo)

![Blind A/B Evaluation Board — Zero-GPU synthetic --mock CLI demo preview](docs/assets/blind-eval-board-preview.png)

> **Zero-GPU synthetic `--mock` CLI demo preview**: Captured directly from `blind_eval_board.html` generated via `python3 -m comfy_eval_bench run --mock` and `python3 -m comfy_eval_bench board`. Synthetic SVG placeholders verify the side-by-side blinded layout, 4-dimension rubric controls, `A / T / B / F` keyboard shortcuts, and zero variant-label leakage without requiring a live GPU backend.

## Key Components

1. **ComfyUI Custom Node (`comfy_eval_nodes.py` + `__init__.py` + `pyproject.toml`)**
   - Installable into `ComfyUI/custom_nodes/comfy-eval-bench` (ships with `[tool.comfy]` ComfyUI Registry / Manager metadata).
   - `EvalMetadataLogger` passes the `IMAGE` payload through untouched while writing a `.eval.json` sidecar beside outputs with `seed`, `base_model`, decoupled `lora_model_weight` / `lora_clip_weight`, `controlnet_type`, `controlnet_strength`, `sampler`, `scheduler`, `steps`, `cfg`, `latency_ms`, and optional CUDA/MPS peak VRAM (gracefully degrading when `torch` or a GPU is unavailable).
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

- **ComfyUI Web-UI Draggable Canvas Workflow**: [`workflows/dual_character_lora_controlnet_ui.json`](workflows/dual_character_lora_controlnet_ui.json) — LiteGraph `version: 0.4` format with 5 color-coded non-overlapping visual groups; drag and drop directly onto the ComfyUI web canvas.
- **ComfyUI API `/prompt` Workflow**: [`workflows/dual_character_lora_controlnet_eval.json`](workflows/dual_character_lora_controlnet_eval.json) — Parameterized API-format template consumed by `python3 -m comfy_eval_bench run`.
- **Example Experiment Matrix**: [`examples/matrix_openpose_vs_depth.json`](examples/matrix_openpose_vs_depth.json) — Ready-to-run fixed-seed matrix covering all four evaluation categories.
- **Engineering Design Notes**: [`docs/workflow-design.md`](docs/workflow-design.md) — Bilingual (English / 中文) notes on LoRA weight decoupling, regional mask isolation, OpenPose vs Depth trade-offs, and productionization (workflow versioning, async task lifecycle, resident base-model + LRU LoRA VRAM governance, and FP8/INT8 quantization).
- **Real Pipeline Case Study**: [`docs/case-study-multi-ref-and-wan22.md`](docs/case-study-multi-ref-and-wan22.md) — Measured `Qwen-Image 2.1` int8 multi-reference dual-character locking, Round 1 -> Round 2 visual QA failure/fix (`FLIP_DUO_INPLACE`), and `Wan 2.2 I2V` motion comparison.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## Scope & Transparency Note

- This repository ships with a `--mock` synthetic SVG generator so anyone (and GitHub Actions CI) can verify workflow patching, sidecar logging, deterministic blind shuffling, and report aggregation without a GPU.
- All outputs produced under `--mock` are explicitly marked as `MOCK SYNTHETIC SAMPLE` / `Zero-GPU synthetic --mock demo preview` in the rendered previews, sidecars, manifest, blind-review UI, and summary reports. This repository does **not** fabricate GPU benchmark numbers or live visual quality scores.

## License

- **Code, Custom Node, Workflows & Docs**: [MIT](LICENSE) — Copyright (c) 2026 Detong Zhang
- **Showcase Media (`docs/showcase/ai-mascot-sway/`)**: Original character sheets © **ZipZipPipe** (`lmy414/ai-chan-sheets`), **CC BY-NC-SA 4.0** (Non-Commercial fan art showcase only; excluded from the MIT license — see [`docs/showcase/ai-mascot-sway/ATTRIBUTION.md`](docs/showcase/ai-mascot-sway/ATTRIBUTION.md)).
