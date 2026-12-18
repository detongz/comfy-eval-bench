# Workflow Architecture & Production Design (`docs/workflow-design.md`)

> Bilingual engineering reference (English + 中文) for multi-character LoRA + ControlNet storyboard workflows, fixed-seed blind evaluation, and production pipeline governance.

---

## 1. Why Decouple LoRA `strength_model` vs `strength_clip`? / 为什么拆分 LoRA 的 Model 与 CLIP 权重？

### Engineering Rationale (EN)
When stacking two character LoRAs in a single ComfyUI graph (`CharA_LoRA` -> `CharB_LoRA`), setting `strength_model == strength_clip` (e.g., `0.85 / 0.85` for both) frequently causes **prompt collapse and cross-character semantic leakage**:
- **UNet (`strength_model`)** controls visual structure, facial geometry, line style, and outfit texture. Keeping `strength_model` in the `0.70–0.80` band preserves character identity cleanly.
- **Text Encoder (`strength_clip`)** shifts token embeddings globally across the prompt. When two character LoRAs both push CLIP aggressively, trigger tokens compete and overwrite pose/scene/expression words (e.g., camera angle or hand action stops responding to the prompt).
- **Practice**: Lower `strength_clip` relative to `strength_model` (e.g., `0.75 / 0.55` for Character A and `0.72 / 0.50` for Character B), and pair with explicit per-character trigger tokens inside regionally masked conditioning branches.

### 工程实践说明（中文）
在同一个 ComfyUI 图中并行加载双角色 LoRA 时，如果习惯性把 `strength_model` 与 `strength_clip` 设为相等的高权重，极易引发**语义抢占与画风过拟合**：
- **`strength_model`（UNet 权重）** 主要决定人物五官轮廓、线条风格与服饰特征，通常维持在 `0.70–0.80` 即可稳定保真；
- **`strength_clip`（文本编码器权重）** 会改写全局词向量分布。双 LoRA 同时高强度改写 CLIP 时，两个角色的触发词会相互覆盖，且景别、动作、表情等场景提示词会明显钝化。
- **落地策略**：将 `strength_clip` 压低至 `0.45–0.60`，把“角色特征”主要交给 UNet 侧的 `strength_model`，把“场景、姿态、手部交互”的控制权留给全局文本条件与 ControlNet。

---

## 2. Regional Mask Isolation for Dual-Character Scenes / 双角色区域 Mask 隔离防串脸

### Why Global Prompts Fail in Two-Character Panels
In diffusion cross-attention, attributes like hair color, eye shape, and jacket color attach globally to any salient face token. Without spatial isolation, loading two character LoRAs yields "twin faces" (both characters inherit Character A's face) or swapped hair/clothing colors.

### Graph Pattern (`workflows/dual_character_lora_controlnet_eval.json`)
1. **Global Scene Conditioning (`Node 4`)**: Carries lighting, camera framing, art medium, and shared background—never character-specific appearance traits.
2. **Spatial Area + Mask Isolation (`Nodes 8–13`)**: Each character's trigger token and appearance prompt are bound to their own region via `ConditioningSetArea` + `ConditioningSetMask`, then merged via `ConditioningCombine` (`Nodes 14–15`).
3. **Stage-2 Masked Detail Refinement (`Nodes 22–25`)**: After base composition converges (`Stage1_Base_KSampler`, `denoise=1.0`), a second low-denoise pass (`denoise=0.32–0.38`) repairs fine facial geometry, eye alignment, and finger separation without altering global layout.

### 中文要点
双人同框场景最常见的问题是“双人串脸 / 串发色 / 串服装”。核心解法是**三层条件解耦**：
- **全局提示词**只描述光照、机位、背景和画面质感，不写角色外貌；
- **左右区域 Mask** 通过 `ConditioningSetArea` + `ConditioningSetMask` 把角色 A 与角色 B 的触发词和外貌描述严格隔离到对应画幅区域；
- **二阶段局部精修（类 FaceDetailer 低重绘通道）** 用 `0.32–0.38` 的 `denoise` 单独收敛人脸与手部细节，避免为了修脸而推翻第一阶段的构图和肢体关系。

---

## 3. Fixed-Seed Evaluation Rubric: OpenPose vs Depth / 固定 Seed 评测标准

### Why Fixed-Seed + Blind Pairwise Beats Ad-Hoc Eyeballing
Comparing workflow changes across different seeds confounds sampler noise with architectural impact. In `comfy-eval-bench`, every case fixes `(seed, base_model, sampler, scheduler, steps, cfg)` and varies only the target conditioning axis (e.g., `openpose_ctrl` vs `depth_ctrl`).

| Axis | OpenPose ControlNet | Depth ControlNet | What Fixed-Seed Evaluation Measures |
|---|---|---|---|
| **Skeletal Pose & Limb Angles** | Strong explicit joint constraints; great for expressive gestures and limb placement. | Inferred indirectly from depth silhouettes; can drift on thin limbs if depth map is noisy. | Pose accuracy on `hand_pose` and `dual_character_interaction`. |
| **Occlusion & Depth Ordering** | Weaker when two characters overlap or exchange props across depth planes. | Strong foreground/background separation and natural occlusion boundaries. | Occlusion coherence and prop contact in `dual_character_interaction`. |
| **Stray Lines & Texture Bleed** | Minimal surface over-constraining; cleaner background ink if strength <= `0.75`. | High strength (> `0.80`) can imprint depth-map contour halos or muddy fine ink lines. | `Stray-Line Artifacts` dimension + end-percent scheduling (`end_percent=0.78–0.82`). |
| **Latency & Overhead** | Lightweight skeleton preprocessor; predictable runtime. | Depth estimation + heavier spatial conditioning slightly increases latency. | Measured via `latency_ms` (mean / p50 / p95) in `manifest.jsonl`. |

### 4 Mandatory Test Categories & 4 Review Dimensions
- **Categories**: `single_portrait`, `dual_character_interaction`, `hand_pose`, `local_inpaint`.
- **Blinded Review Dimensions**:
  1. **Character Consistency（角色一致性）**: Does each character match their LoRA identity without cross-character bleed?
  2. **Face & Hand Quality（人脸与手部质量）**: Eye symmetry, expression naturalness, finger count, and grip plausibility.
  3. **Prompt Adherence（提示词遵循度）**: Framing, props, lighting, and character action match the script beat.
  4. **Stray-Line Artifacts（杂线与伪影控制）**: Absence of unwanted ink lines, halo borders, or smudged overlaps.

---

## 4. Production Pipeline Architecture / 线上生产化改造方案

Turning a working ComfyUI graph into a reliable multi-user generation service requires solving four systems problems beyond prompt engineering:

### 4.1 Versioned Workflow JSON & Canary Rollout / 工作流版本管理与灰度
- Store API-format workflow JSONs as immutable, versioned artifacts (`workflow_id@v1.4.0`, hashed by SHA-256 fingerprint).
- Never mutate a live production graph in place; gate every new workflow version or LoRA weight update behind a fixed-seed `comfy-eval-bench` regression run + human blind-review sign-off before routing 10% -> 50% -> 100% traffic.

### 4.2 Async Task Lifecycle, Idempotency & Callbacks / 异步任务生命周期治理
- **State Machine**: `QUEUED -> DISPATCHED -> RUNNING -> REVIEW_PENDING (optional human checkpoint) -> SUCCEEDED | FAILED | CANCELLED | TIMED_OUT`.
- **Idempotency**: Key jobs by `(tenant_id, request_idempotency_key)` or `(workflow_fingerprint, params_hash)` so retries never double-bill GPU seconds or produce duplicate assets.
- **Timeouts & Cancellation**: Enforce queue-wait SLA and per-node execution timeout; propagate user cancellation to ComfyUI `/interrupt` and clean up orphan temp files.
- **Durable Manifest & Callback**: Persist generation metadata (`seed`, `workflow_fingerprint`, `latency_ms`, `peak_vram_mb`, asset URI) before firing webhook/IM callbacks to the storyboard UI.

### 4.3 GPU VRAM Governance: Resident Base Model + LRU LoRA Hot-Loading / 显存治理
- **Pin the shared base checkpoint (`UNet + VAE + CLIP`)** in VRAM per worker pool so requests sharing a base model never pay cold checkpoint reload latency.
- **LRU LoRA Adapter Cache**: Keep hot character LoRAs in pinned host RAM / fast NVMe and apply/evict adapter weights via an LRU policy; route requests by `base_model` affinity (sticky worker pools) to avoid thrashing checkpoints across tenants.
- **Bounded Queue Concurrency**: Cap in-flight ComfyUI executions per GPU (`concurrency=1` per card for high-res dual-stage SDXL/Flux pipelines) and scale horizontally via stateless workers pulling from a priority queue.

### 4.4 FP8 / INT8 Quantization Trade-offs / 量化权衡
- **FP8 (E4M3 / E5M2)** on Hopper/Ada GPUs (e.g., H100 / L40S / RTX 4090): Cuts UNet VRAM footprint roughly in half and improves throughput with minimal visual degradation on modern checkpoints; always keep **VAE in FP32/BF16** to prevent color banding or NaN blacks.
- **INT8 / NF4**: Useful on constrained 16–24 GB cards, but can amplify fine lineart jitter and subtle facial drift when stacking multiple LoRAs.
- **Verification Gate**: Treat quantization changes identically to ControlNet changes—run fixed-seed `BF16/FP16` vs `FP8` pairs through `comfy-eval-bench board` and verify both `Stray-Line Artifacts` win-rate parity and P95 latency gain before promoting to production.
