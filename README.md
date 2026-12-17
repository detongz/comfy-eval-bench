# comfy-eval-bench

[![CI](https://github.com/detongz/comfy-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/detongz/comfy-eval-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB.svg)](pyproject.toml)

A zero-dependency Python 3.8+ evaluation toolkit and ComfyUI custom node for **fixed-seed LoRA & ControlNet regression testing** and **local pairwise A/B blind review**.

Built to solve a recurring production problem in AI visual pipelines (such as multi-character storyboard generation): replacing subjective "looks fine to me" eyeballing with repeatable fixed-seed experiment matrices, structured JSON sidecar logging, blinded human evaluation, and win-rate / latency reporting.

## Architecture

```mermaid
flowchart LR
    A[API-Format Workflow Template<br/>Dual LoRA + Regional Mask + ControlNet] --> B[comfy_eval_bench run<br/>Matrix Patcher & Idempotent Runner]
    M[Experiment Matrix JSON<br/>Categories x Fixed Seeds x Variants] --> B
    B -->|Live Mode: /prompt, /history, /view| C[ComfyUI Server +<br/>EvalMetadataLogger Node]
    B -->|--mock Mode: Zero-GPU Synthetic SVG| D[Synthetic Preview Generator]
    C --> E[manifest.jsonl + Images + .eval.json Sidecars]
    D --> E
    E --> F[comfy_eval_bench board<br/>Deterministic Shuffle & Blinding]
    F --> G[blind_eval_board.html<br/>Self-Contained Local Review UI]
    F --> H[blind_key.json<br/>Separated Unblinding Key]
    G -->|Export JSON / CSV Votes| I[comfy_eval_bench summarize]
    H --> I
    E --> I
    I --> J[Markdown & JSON Report<br/>Win Rates, Category/Rubric Breakdown, Latency]
```

## Key Components

1. **ComfyUI Custom Node (`comfy_eval_nodes.py` + `__init__.py`)**
   - Installable directly into `ComfyUI/custom_nodes/comfy-eval-bench`.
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

## Quickstart (Live ComfyUI Server)

1. Install the custom node into ComfyUI:
   ```bash
   cd /path/to/ComfyUI/custom_nodes
   git clone https://github.com/detongz/comfy-eval-bench.git
   ```
   Restart ComfyUI; `Eval Metadata Logger (comfy-eval-bench)` appears under `evaluation/comfy-eval-bench`.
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

## Included Reference Workflow & Design Docs

- [`workflows/dual_character_lora_controlnet_eval.json`](workflows/dual_character_lora_controlnet_eval.json): Valid API-format template demonstrating dual-character dual-LoRA loading with decoupled Model/CLIP weights, regional mask isolation, ControlNet conditioning (OpenPose vs Depth), Stage-2 low-denoise facial refinement, and `EvalMetadataLogger`.
- [`examples/matrix_openpose_vs_depth.json`](examples/matrix_openpose_vs_depth.json): Ready-to-run fixed-seed matrix covering all four evaluation categories.
- [`docs/workflow-design.md`](docs/workflow-design.md): Bilingual (English / 中文) engineering notes on LoRA weight decoupling, regional mask isolation, OpenPose vs Depth evaluation trade-offs, and productionization (workflow versioning, async task lifecycle, resident base-model + LRU LoRA VRAM governance, and FP8/INT8 quantization).

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## Scope & Transparency Note

- This repository ships with a `--mock` synthetic SVG generator so anyone (and GitHub Actions CI) can verify workflow patching, sidecar logging, deterministic blind shuffling, and report aggregation without a GPU.
- All outputs produced under `--mock` are explicitly marked as `MOCK SYNTHETIC SAMPLE` in the rendered previews, sidecars, manifest, blind-review UI, and summary reports. This repository does **not** fabricate GPU benchmark numbers or live visual quality scores.

## License

[MIT](LICENSE) — Copyright (c) 2026 Detong Zhang
