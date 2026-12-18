# Case Study: Multi-Reference Dual-Character Locking, Iterative Visual QA & Wan 2.2 I2V Motion Synthesis

> **Showcase Media Attribution & License**: Original character sheets (`DeepSeek Whale Maid` & `Claude Ojou-sama`) © **ZipZipPipe** via [`lmy414/ai-chan-sheets`](https://github.com/lmy414/ai-chan-sheets), licensed under **CC BY-NC-SA 4.0 (Non-Commercial fan art showcase only; excluded from the MIT code license)**. See [`docs/showcase/ai-mascot-sway/ATTRIBUTION.md`](showcase/ai-mascot-sway/ATTRIBUTION.md).
>
> **Sway Motion & Pose Reference Inspiration**: Two-beat sway rhythm inspired by the indie game **Drunken Goddess Reflux** (`PUKEY GODDESS SHOT TRICK` / 《酒鬼女神的酒诡》), using a single-frame pose breakdown reference shared by Xiaohongshu creator **奶糖** for non-commercial technical QA study (no original game assets, audio, or source template sketches are redistributed here; background audio mentioned locally was never published and is omitted).
>
> **Creator Respect & Takedown Notice**: All gallery renders and GIFs are strictly non-commercial technical QA demonstrations and will be removed or replaced immediately upon request by any referenced creator (ZipZipPipe, the game creators, or 奶糖).

This case study documents a real end-to-end AIGC character-locking and animation workflow—covering measured inference telemetry, a concrete Round 1 -> Round 2 dual-character visual QA failure and fix, and a quantitative comparison between pose-locked 2-beat loops and `Wan 2.2 I2V` continuous motion synthesis. These exact failure modes motivate the regression testing and blind-review architecture in **`comfy-eval-bench`**.

<p align="center">
  <img src="showcase/ai-mascot-sway/duo-canonical-sway.gif" alt="Dual-character canonical 120 BPM sway loop (DeepSeek Whale Maid and Claude Ojou-sama)" width="360" />
</p>

---

## 1. Multi-Reference Character Locking (`Qwen-Image 2.1` int8)

To preserve canonical costume details across both solo and dual-character frames without identity drift or outfit bleed (e.g., whale-fin ears, looped ahoge, embroidered apron whale, and whale tail on the left character; orange chrysanthemum hairpiece, gold-trimmed capelet, laced cuffs, and tricolor skirt on the right character), generation ran on **Qwen-Image 2.1 (int8)** with clean canonical character sheets and pose guides:

- **Model Stack**: `qwen_image_2.1_int8_convrot.safetensors` + `qwen3vl_8b_int8_convrot.safetensors` + `qwen_image_2.1_vae_bf16.safetensors`
- **Generation Parameters**: `1024×1024`, `30–32 steps`, `cfg=4.5`, sampler/scheduler `er_sde/simple`
- **Observed Range Across 6 Canonical Keyframes**: **`15.4–32.1s/frame`** latency and **`18,920–21,560 MiB`** peak VRAM (`18.5–21.1 GiB`)

### Measured Per-Frame Telemetry (Canonical Keyframes)

| Keyframe | Scope | Pass | Latency | Peak VRAM | Visual QA Result |
| --- | --- | --- | ---: | ---: | --- |
| `deepseek-maid_L` | Solo (Left beat) | Round 1 | `32.1s` | `18,920 MiB` | Passed |
| `deepseek-maid_R` | Solo (Right beat) | Round 1 | `19.6s` | `21,474 MiB` | Passed |
| `claude-lady_L` | Solo (Left beat) | Round 1 | `15.4s` | `18,924 MiB` | Passed |
| `claude-lady_R` | Solo (Right beat) | Round 1 | `16.5s` | `21,476 MiB` | Passed |
| `duo-canonical_L` | Dual-character (Left beat) | Round 1 | `17.5s` | `21,560 MiB` | Passed |
| `duo-canonical_R` | Dual-character (Right beat) | **Round 2 (Fixed)** | **`18.7s`** | **`18,944 MiB`** | **Passed** |

---

## 2. Iterative Visual QA: Round 1 Failure Analysis -> Round 2 Fix

A structured 6-panel contact-sheet inspection caught a classic **multi-character spatial & pose desync** defect that single-character smoke checks missed completely.

### Round 1 — Defects Caught on `duo-canonical_R`

![Round 1 QA contact sheet showing arm mirror desync and cropped feet on duo-canonical_R](showcase/ai-mascot-sway/round1-qa-failure-analysis.jpg)

While all four solo poses and `duo-canonical_L` passed canonical checks on the first pass (clean hair/outfit fidelity, zero text artifacts, intact ahoge), visual QA on the bottom-right tile (`duo-canonical_R`) flagged two blocking defects:
1. **Right-side character arm mirror desync**: `Claude Ojou-sama` (right) failed to mirror her raised arm cleanly to the right-sway beat, breaking left/right motion symmetry against `DeepSeek Whale Maid`.
2. **Cropped feet & lower skirt proportion drift**: Both characters' shoes and lower skirt hems were cropped at the bottom frame boundary, causing vertical scale jitter when alternated with `duo-canonical_L`.

### Round 2 — Verified Fix via `FLIP_DUO_INPLACE` Guidance + Pose Lock

![Round 2 QA contact sheet verifying fixed duo-canonical_R pose symmetry and full-body alignment](showcase/ai-mascot-sway/round2-qa-verified.jpg)

To eliminate both failure modes without losing character placement (left vs. right slot assignment):
- Constructed a **`FLIP_DUO_INPLACE`** structural guide by horizontally mirroring each character **in place** from the verified `duo-canonical_L` frame (keeping Left/Right slot positions fixed while flipping each character's silhouette).
- Combined `FLIP_DUO_INPLACE` with `pose_duo_right` pose-lock conditioning to regenerate `duo-canonical_R` (`18.7s`, `18,944 MiB` peak VRAM).
- **Round 2 Verification**: All 6 canonical frames passed — zero outfit/hair color bleed between characters, full-body proportions and shoes aligned between `L` and `R`, and 100% synchronized arm/hip sway across beats.

---

## 3. Motion Synthesis Comparison: Pose-Locked 2-Beat Loop vs. `Wan 2.2 I2V`

Starting from the verified canonical keyframes, two animation approaches were evaluated side-by-side: a deterministic **2-beat pose-locked loop** vs. **`Wan 2.2 I2V`** neural image-to-video seeded from `deepseek-maid_L`.

![Timestamped frame comparison between 2-beat pose-locked sway and Wan 2.2 I2V 5-second motion synthesis](showcase/ai-mascot-sway/wan22-i2v-comparison.jpg)

| Dimension | Symmetric 2-Beat Pose-Locked Loop | `Wan 2.2 I2V` (5s Continuous Motion) |
| --- | --- | --- |
| **Resolution & Cadence** | `512×512`, `20 frames @ 50ms` (`1.00s` seamless loop, `120 BPM`) | `512×512`, `81 frames @ 16fps` (`5.0s` continuous clip) |
| **Output Footprint / Compute** | `2.22–2.60 MB` GIF (`duo-canonical-sway.gif`: `2.25 MB`) from `1024×1024` keyframes (`15.4–32.1s/frame`, `18,920–21,560 MiB` peak VRAM) | `84.0s` generation latency, `20,980 MiB` peak VRAM |
| **Motion Character** | Crisp beat-locked rhythm, exact L/R geometric symmetry, zero temporal identity drift across infinite loops | Smooth continuous transition from left sway to right sway and back, with natural secondary hair flow, ahoge bounce, and whale-tail swing |
| **Primary QA Risks** | Frame-to-frame scale/crop mismatch or mirror desync between L/R keyframes (caught in Round 1 above) | Subtle costume detail softening or temporal hand/accessory drift over longer horizons |
| **Best Fit** | Sticker/emote loops, beat-synced short edits, strict character-sheet fidelity | Organic secondary physics (hair, ribbons, tails) and expressive continuous motion previews |

---

## 4. How These Failure Modes Motivate `comfy-eval-bench`

The bugs surfaced in this real pipeline directly mirror why ad-hoc eyeballing fails in production ComfyUI workflows—and map one-to-one onto `comfy-eval-bench`'s design:

1. **Deterministic Telemetry (`EvalMetadataLogger` Sidecars)**:
   Recording exact `seed`, model/LoRA weights, ControlNet strength, sampler/scheduler, `latency_ms`, and `peak_vram_mb` in `.eval.json` sidecars alongside every render makes Round 1 vs. Round 2 diffs auditable and reproducible.
2. **Targeted Multi-Category Fixed-Seed Matrices (`python3 -m comfy_eval_bench run`)**:
   Solo portraits passed in Round 1 while the dual-character frame failed on arm symmetry and framing. Splitting fixed-seed suites into `single_portrait`, `dual_character_interaction`, `hand_pose`, and `local_inpaint` forces regressions to surface before deployment.
3. **Blinded Pairwise Human Review (`python3 -m comfy_eval_bench board` + `summarize`)**:
   When tuning conditioning guidance (e.g., OpenPose vs. Depth, or comparing pose-locked vs. neural motion variants), SHA-256 shuffled A/B presentation with structured rubric dimensions (`Character Consistency`, `Face & Hand Quality`, `Prompt Adherence`, `Stray-Line Artifacts`) prevents confirmation bias and aggregates both win rates and P50/P95 latency in one report.

---

*Attribution reminder: Showcase media in `docs/showcase/ai-mascot-sway/` depicts fan-art character designs © ZipZipPipe (`lmy414/ai-chan-sheets`), CC BY-NC-SA 4.0 Non-Commercial only, excluded from this repository's MIT code license.*

*Motion & pose reference note: Two-beat sway rhythm inspired by **Drunken Goddess Reflux** (`PUKEY GODDESS SHOT TRICK` / 《酒鬼女神的酒诡》) with a single-frame pose breakdown reference shared by Xiaohongshu creator **奶糖**; no original game assets, audio, or source template sketches are redistributed. All gallery renders and GIFs are strictly non-commercial technical QA demonstrations and will be removed or replaced immediately upon request by any referenced creator (ZipZipPipe, the game creators, or 奶糖).*
