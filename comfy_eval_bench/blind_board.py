"""Deterministic pairwise A/B blind-review HTML board generator."""

import base64
import hashlib
import itertools
import json
import mimetypes
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from comfy_eval_bench import EVAL_DIMENSIONS
from comfy_eval_bench.runner import load_manifest


def _image_to_data_uri(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    if not mime:
        ext = os.path.splitext(image_path)[1].lower()
        if ext == ".svg":
            mime = "image/svg+xml"
        elif ext == ".webp":
            mime = "image/webp"
        elif ext in (".jpg", ".jpeg"):
            mime = "image/jpeg"
        else:
            mime = "image/png"
    with open(image_path, "rb") as handle:
        raw = handle.read()
    encoded = base64.b64encode(raw).decode("ascii")
    return "data:{};base64,{}".format(mime, encoded)


def _deterministic_swap(salt: str, case_id: str, seed: int, v1: str, v2: str) -> bool:
    token = "{}|{}|{}|{}|{}".format(salt, case_id, int(seed), v1, v2)
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return (digest[0] & 1) == 1


def _latest_succeeded_by_key(
    records: Sequence[Dict[str, Any]],
) -> Dict[Tuple[str, int, str], Dict[str, Any]]:
    latest: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    for rec in records:
        if rec.get("status") != "succeeded":
            continue
        if not rec.get("image_path"):
            continue
        key = (str(rec["case_id"]), int(rec["seed"]), str(rec["variant_id"]))
        latest[key] = rec
    return latest


def build_blind_pairs(
    manifest_path: str,
    salt: str = "comfy-eval-bench-v1",
    variants_filter: Optional[Sequence[str]] = None,
    embed_images: bool = True,
    html_dir: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build blinded pairs for the HTML UI and unblinded mapping records for blind_key.json."""
    manifest_abs = os.path.abspath(manifest_path)
    run_dir = os.path.dirname(manifest_abs)
    records = load_manifest(manifest_abs)
    latest = _latest_succeeded_by_key(records)

    if not latest:
        raise ValueError("No succeeded records found in manifest: {}".format(manifest_path))

    # Group by (case_id, seed)
    grouped: Dict[Tuple[str, int], Dict[str, Dict[str, Any]]] = {}
    all_variants_set = set()
    modes_seen = set()
    experiment_name = "comfy-eval-bench"

    for (case_id, seed, variant_id), rec in latest.items():
        if variants_filter and variant_id not in variants_filter:
            continue
        grouped.setdefault((case_id, seed), {})[variant_id] = rec
        all_variants_set.add(variant_id)
        modes_seen.add(str(rec.get("mode", "live")))
        if rec.get("experiment_name"):
            experiment_name = str(rec["experiment_name"])

    ordered_variants = (
        list(variants_filter) if variants_filter else sorted(all_variants_set)
    )
    if len(ordered_variants) < 2:
        raise ValueError(
            "Need at least 2 variants with succeeded runs to build pairwise comparisons."
        )

    ui_pairs: List[Dict[str, Any]] = []
    key_entries: List[Dict[str, Any]] = []

    pair_index = 0
    for case_id, seed in sorted(grouped.keys(), key=lambda x: (x[0], x[1])):
        by_variant = grouped[(case_id, seed)]
        available = [v for v in ordered_variants if v in by_variant]
        for v1, v2 in itertools.combinations(available, 2):
            pair_index += 1
            swap = _deterministic_swap(salt, case_id, seed, v1, v2)
            left_variant, right_variant = (v2, v1) if swap else (v1, v2)
            left_rec = by_variant[left_variant]
            right_rec = by_variant[right_variant]

            left_abs = (
                left_rec["image_path"]
                if os.path.isabs(left_rec["image_path"])
                else os.path.join(run_dir, left_rec["image_path"])
            )
            right_abs = (
                right_rec["image_path"]
                if os.path.isabs(right_rec["image_path"])
                else os.path.join(run_dir, right_rec["image_path"])
            )

            if embed_images:
                left_src = _image_to_data_uri(left_abs)
                right_src = _image_to_data_uri(right_abs)
            else:
                base_dir = html_dir or run_dir
                left_src = os.path.relpath(left_abs, base_dir)
                right_src = os.path.relpath(right_abs, base_dir)

            pair_hash = hashlib.sha256(
                "{}|{}|{}|{}|{}".format(salt, case_id, seed, left_variant, right_variant).encode(
                    "utf-8"
                )
            ).hexdigest()[:10]
            pair_id = "pair_{:03d}_{}".format(pair_index, pair_hash)

            category = str(left_rec.get("category", "single_portrait"))
            prompt_summary = str(left_rec.get("prompt_summary", case_id))

            ui_pairs.append(
                {
                    "pair_id": pair_id,
                    "index": pair_index,
                    "case_id": case_id,
                    "category": category,
                    "seed": int(seed),
                    "prompt_summary": prompt_summary,
                    "left_src": left_src,
                    "right_src": right_src,
                }
            )
            key_entries.append(
                {
                    "pair_id": pair_id,
                    "case_id": case_id,
                    "category": category,
                    "seed": int(seed),
                    "left_variant": left_variant,
                    "right_variant": right_variant,
                    "left_image": left_rec["image_path"],
                    "right_image": right_rec["image_path"],
                    "left_latency_ms": left_rec.get("latency_ms"),
                    "right_latency_ms": right_rec.get("latency_ms"),
                }
            )

    if not ui_pairs:
        raise ValueError("No overlapping (case_id, seed) pairs found across selected variants.")

    meta = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_name": experiment_name,
        "salt": salt,
        "manifest_path": manifest_abs,
        "pair_count": len(ui_pairs),
        "is_mock": "mock" in modes_seen,
        "modes": sorted(modes_seen),
        "dimensions": [{"id": d_id, "label": d_label} for d_id, d_label in EVAL_DIMENSIONS],
    }
    return ui_pairs, key_entries, meta


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>__TITLE__</title>
  <style>
    :root {
      --bg: #0b101b;
      --panel: #131b2c;
      --panel-alt: #182238;
      --border: #263451;
      --text: #e6edf7;
      --muted: #93a4c3;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.16);
      --green: #34d399;
      --amber: #fbbf24;
      --red: #f87171;
      --purple: #a78bfa;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 10;
      background: rgba(11, 16, 27, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand h1 {
      margin: 0;
      font-size: 16px;
      font-weight: 650;
      letter-spacing: 0.2px;
    }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--muted);
    }
    .badge.mock {
      color: #fef3c7;
      background: rgba(251, 191, 36, 0.16);
      border-color: rgba(251, 191, 36, 0.45);
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    input[type="text"], select, textarea {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 13px;
    }
    button {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 13px;
      font-weight: 550;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease, transform 0.05s ease;
    }
    button:hover { border-color: var(--accent); background: #1e2c49; }
    button:active { transform: translateY(1px); }
    button.primary {
      background: rgba(56, 189, 248, 0.18);
      border-color: var(--accent);
      color: #e0f2fe;
    }
    main {
      max-width: 1360px;
      margin: 0 auto;
      padding: 18px 20px 36px;
    }
    .mock-notice {
      display: none;
      margin-bottom: 14px;
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid rgba(251, 191, 36, 0.45);
      background: rgba(251, 191, 36, 0.1);
      color: #fde68a;
      font-size: 13px;
    }
    .mock-notice.visible { display: block; }
    .meta-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 16px;
      margin-bottom: 14px;
    }
    .meta-left {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      font-size: 13px;
    }
    .progress-wrap {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 12px;
      color: var(--muted);
    }
    .progress-track {
      width: 140px;
      height: 8px;
      border-radius: 999px;
      background: var(--panel-alt);
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .progress-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), var(--green));
      transition: width 0.2s ease;
    }
    .stage {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-bottom: 16px;
    }
    @media (max-width: 860px) {
      .stage { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 2px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      transition: border-color 0.15s ease;
    }
    .card.selected-win { border-color: var(--green); }
    .card.selected-tie { border-color: var(--amber); }
    .card.selected-fail { border-color: var(--red); }
    .card-head {
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: var(--panel-alt);
      font-size: 13px;
      font-weight: 600;
    }
    .img-wrap {
      background: #070b13;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 12px;
      min-height: 360px;
    }
    .img-wrap img {
      max-width: 100%;
      max-height: 540px;
      object-fit: contain;
      border-radius: 8px;
      display: block;
    }
    .vote-panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      display: grid;
      gap: 16px;
    }
    .overall-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .overall-buttons {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }
    .vote-btn {
      min-width: 118px;
      padding: 10px 14px;
      font-size: 14px;
      font-weight: 650;
    }
    .vote-btn kbd {
      display: inline-block;
      margin-left: 6px;
      padding: 1px 5px;
      font-size: 11px;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.08);
      color: var(--muted);
    }
    .vote-btn.active-A, .vote-btn.active-B {
      background: rgba(52, 211, 153, 0.2);
      border-color: var(--green);
      color: #d1fae5;
    }
    .vote-btn.active-Tie {
      background: rgba(251, 191, 36, 0.2);
      border-color: var(--amber);
      color: #fef3c7;
    }
    .vote-btn.active-BothFail {
      background: rgba(248, 113, 113, 0.2);
      border-color: var(--red);
      color: #fee2e2;
    }
    .dim-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(255px, 1fr));
      gap: 10px;
    }
    .dim-box {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }
    .dim-title {
      font-size: 12px;
      font-weight: 650;
      color: var(--text);
      margin-bottom: 8px;
    }
    .dim-choices {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 6px;
    }
    .dim-btn {
      padding: 5px 6px;
      font-size: 12px;
      border-radius: 6px;
    }
    .dim-btn.active {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: #e0f2fe;
    }
    .footer-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .notes-input {
      flex: 1 1 320px;
      min-height: 38px;
      resize: vertical;
    }
    .shortcut-hint {
      font-size: 12px;
      color: var(--muted);
    }
    .empty-state {
      text-align: center;
      padding: 48px 16px;
      color: var(--muted);
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>__TITLE__</h1>
      <span class="badge">Blind A/B Review</span>
      <span id="mockBadge" class="badge mock" style="display:none;">MOCK SYNTHETIC DATA</span>
    </div>
    <div class="controls">
      <input id="reviewerInput" type="text" placeholder="Reviewer name (optional)" aria-label="Reviewer name" />
      <select id="categoryFilter" aria-label="Filter by category">
        <option value="all">All categories</option>
      </select>
      <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:5px;">
        <input id="unvotedOnly" type="checkbox" /> Unvoted only
      </label>
      <button id="exportJsonBtn" class="primary" type="button">Export JSON</button>
      <button id="exportCsvBtn" type="button">Export CSV</button>
      <button id="clearVotesBtn" type="button">Reset</button>
    </div>
  </header>

  <main>
    <div id="mockNotice" class="mock-notice">
      <strong>Synthetic Sample Mode:</strong> These previews were generated with <code>--mock</code> without a live ComfyUI GPU backend. Use them only to verify the evaluation pipeline, blind shuffle, and vote aggregation.
    </div>

    <div class="meta-bar">
      <div class="meta-left">
        <strong id="pairCounter">Pair 0 / 0</strong>
        <span id="caseBadge" class="badge">case</span>
        <span id="categoryBadge" class="badge">category</span>
        <span id="seedBadge" class="badge">seed</span>
        <span id="promptSummary" style="color:var(--muted);"></span>
      </div>
      <div class="progress-wrap">
        <span id="progressText">0 / 0 voted</span>
        <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>
        <button id="prevBtn" type="button">&larr; Prev</button>
        <button id="nextBtn" type="button">Next &rarr;</button>
      </div>
    </div>

    <div id="emptyState" class="empty-state" style="display:none;">
      No pairs match the current filter.
    </div>

    <div id="reviewArea">
      <section class="stage">
        <article id="cardA" class="card">
          <div class="card-head">
            <span>Candidate A (Left)</span>
            <span class="badge">Blinded</span>
          </div>
          <div class="img-wrap"><img id="imgA" alt="Candidate A" /></div>
        </article>
        <article id="cardB" class="card">
          <div class="card-head">
            <span>Candidate B (Right)</span>
            <span class="badge">Blinded</span>
          </div>
          <div class="img-wrap"><img id="imgB" alt="Candidate B" /></div>
        </article>
      </section>

      <section class="vote-panel">
        <div class="overall-row">
          <div>
            <div style="font-size:13px;font-weight:650;">Overall Pairwise Verdict</div>
            <div class="shortcut-hint">Shortcuts: A = Left A, T = Tie, B = Right B, F = Both Fail, &larr;/&rarr; = Prev/Next</div>
          </div>
          <div class="overall-buttons">
            <button class="vote-btn" data-overall="A" type="button">A Wins <kbd>A</kbd></button>
            <button class="vote-btn" data-overall="Tie" type="button">Tie <kbd>T</kbd></button>
            <button class="vote-btn" data-overall="B" type="button">B Wins <kbd>B</kbd></button>
            <button class="vote-btn" data-overall="Both Fail" type="button">Both Fail <kbd>F</kbd></button>
          </div>
        </div>

        <div id="dimGrid" class="dim-grid"></div>

        <div class="footer-row">
          <textarea id="notesInput" class="notes-input" placeholder="Optional notes on facial consistency, hand anatomy, occlusion, or stray lines..."></textarea>
          <div class="shortcut-hint" id="pairIdLabel"></div>
        </div>
      </section>
    </div>
  </main>

  <script>
    const BOARD_META = __BOARD_META_JSON__;
    const PAIRS = __PAIRS_JSON__;
    const STORAGE_KEY = "comfy_eval_bench_votes_" + (BOARD_META.experiment_name || "default") + "_" + (BOARD_META.salt || "v1");

    let votes = {};
    let filteredPairs = PAIRS.slice();
    let currentPos = 0;

    function loadSaved() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (parsed && typeof parsed === "object") {
            votes = parsed.votes || {};
            if (parsed.reviewer) {
              document.getElementById("reviewerInput").value = parsed.reviewer;
            }
          }
        }
      } catch (e) {}
    }

    function persist() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({
          reviewer: document.getElementById("reviewerInput").value || "",
          votes: votes
        }));
      } catch (e) {}
    }

    function ensureVote(pair) {
      if (!votes[pair.pair_id]) {
        votes[pair.pair_id] = {
          pair_id: pair.pair_id,
          case_id: pair.case_id,
          category: pair.category,
          seed: pair.seed,
          overall: "",
          dimensions: {},
          notes: "",
          updated_at_utc: ""
        };
      }
      return votes[pair.pair_id];
    }

    function populateCategoryFilter() {
      const sel = document.getElementById("categoryFilter");
      const cats = Array.from(new Set(PAIRS.map(p => p.category))).sort();
      cats.forEach(c => {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = c;
        sel.appendChild(opt);
      });
    }

    function applyFilter() {
      const cat = document.getElementById("categoryFilter").value;
      const unvotedOnly = document.getElementById("unvotedOnly").checked;
      filteredPairs = PAIRS.filter(p => {
        if (cat !== "all" && p.category !== cat) return false;
        if (unvotedOnly && votes[p.pair_id] && votes[p.pair_id].overall) return false;
        return true;
      });
      if (currentPos >= filteredPairs.length) {
        currentPos = Math.max(0, filteredPairs.length - 1);
      }
      render();
    }

    function updateProgress() {
      const total = PAIRS.length;
      const done = PAIRS.filter(p => votes[p.pair_id] && votes[p.pair_id].overall).length;
      document.getElementById("progressText").textContent = done + " / " + total + " voted";
      const pct = total > 0 ? Math.round((done / total) * 100) : 0;
      document.getElementById("progressFill").style.width = pct + "%";
    }

    function renderDimensions(pair, vote) {
      const grid = document.getElementById("dimGrid");
      grid.innerHTML = "";
      (BOARD_META.dimensions || []).forEach(dim => {
        const box = document.createElement("div");
        box.className = "dim-box";
        const title = document.createElement("div");
        title.className = "dim-title";
        title.textContent = dim.label;
        box.appendChild(title);

        const row = document.createElement("div");
        row.className = "dim-choices";
        ["A", "Tie", "B", "Both Fail"].forEach(choice => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "dim-btn" + (vote.dimensions[dim.id] === choice ? " active" : "");
          btn.textContent = choice === "Both Fail" ? "Fail" : choice;
          btn.addEventListener("click", () => {
            const v = ensureVote(pair);
            v.dimensions[dim.id] = choice;
            v.updated_at_utc = new Date().toISOString();
            persist();
            render();
          });
          row.appendChild(btn);
        });
        box.appendChild(row);
        grid.appendChild(box);
      });
    }

    function render() {
      updateProgress();
      const emptyEl = document.getElementById("emptyState");
      const areaEl = document.getElementById("reviewArea");
      if (!filteredPairs.length) {
        emptyEl.style.display = "block";
        areaEl.style.display = "none";
        document.getElementById("pairCounter").textContent = "Pair 0 / 0";
        return;
      }
      emptyEl.style.display = "none";
      areaEl.style.display = "block";

      const pair = filteredPairs[currentPos];
      const vote = votes[pair.pair_id] || { overall: "", dimensions: {}, notes: "" };

      document.getElementById("pairCounter").textContent =
        "Pair " + (currentPos + 1) + " / " + filteredPairs.length;
      document.getElementById("caseBadge").textContent = pair.case_id;
      document.getElementById("categoryBadge").textContent = pair.category;
      document.getElementById("seedBadge").textContent = "seed " + pair.seed;
      document.getElementById("promptSummary").textContent = pair.prompt_summary || "";
      document.getElementById("pairIdLabel").textContent = "ID: " + pair.pair_id;

      document.getElementById("imgA").src = pair.left_src;
      document.getElementById("imgB").src = pair.right_src;

      const cardA = document.getElementById("cardA");
      const cardB = document.getElementById("cardB");
      cardA.className = "card";
      cardB.className = "card";
      if (vote.overall === "A") cardA.classList.add("selected-win");
      if (vote.overall === "B") cardB.classList.add("selected-win");
      if (vote.overall === "Tie") {
        cardA.classList.add("selected-tie");
        cardB.classList.add("selected-tie");
      }
      if (vote.overall === "Both Fail") {
        cardA.classList.add("selected-fail");
        cardB.classList.add("selected-fail");
      }

      document.querySelectorAll(".vote-btn").forEach(btn => {
        btn.classList.remove("active-A", "active-B", "active-Tie", "active-BothFail");
        const val = btn.getAttribute("data-overall");
        if (vote.overall === val) {
          btn.classList.add("active-" + val.replace(/\s+/g, ""));
        }
      });

      renderDimensions(pair, vote);
      const notesEl = document.getElementById("notesInput");
      if (notesEl.value !== (vote.notes || "")) {
        notesEl.value = vote.notes || "";
      }
    }

    function setOverall(choice) {
      if (!filteredPairs.length) return;
      const pair = filteredPairs[currentPos];
      const v = ensureVote(pair);
      v.overall = choice;
      v.updated_at_utc = new Date().toISOString();
      persist();
      render();
    }

    function buildExportPayload() {
      const reviewer = document.getElementById("reviewerInput").value || "anonymous";
      const rows = PAIRS.filter(p => votes[p.pair_id] && votes[p.pair_id].overall).map(p => {
        const v = votes[p.pair_id];
        return {
          pair_id: p.pair_id,
          case_id: p.case_id,
          category: p.category,
          seed: p.seed,
          overall: v.overall,
          dimensions: v.dimensions || {},
          notes: v.notes || "",
          updated_at_utc: v.updated_at_utc || ""
        };
      });
      return {
        schema_version: "1.0",
        experiment_name: BOARD_META.experiment_name,
        exported_at_utc: new Date().toISOString(),
        reviewer: reviewer,
        is_mock: Boolean(BOARD_META.is_mock),
        votes: rows
      };
    }

    function triggerDownload(filename, content, mimeType) {
      const blob = new Blob([content], { type: mimeType });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }

    function csvEscape(val) {
      const s = String(val == null ? "" : val);
      if (s.includes(",") || s.includes('"') || s.includes("\\n")) {
        return '"' + s.replace(/"/g, '""') + '"';
      }
      return s;
    }

    function exportCsv() {
      const payload = buildExportPayload();
      const dimIds = (BOARD_META.dimensions || []).map(d => d.id);
      const header = ["pair_id", "case_id", "category", "seed", "reviewer", "overall"]
        .concat(dimIds.map(id => "dim_" + id))
        .concat(["notes", "updated_at_utc"]);
      const lines = [header.join(",")];
      payload.votes.forEach(v => {
        const row = [
          v.pair_id,
          v.case_id,
          v.category,
          v.seed,
          payload.reviewer,
          v.overall
        ]
          .concat(dimIds.map(id => (v.dimensions && v.dimensions[id]) || ""))
          .concat([v.notes || "", v.updated_at_utc || ""]);
        lines.push(row.map(csvEscape).join(","));
      });
      triggerDownload("blind_eval_votes.csv", lines.join("\\n") + "\\n", "text/csv;charset=utf-8");
    }

    document.querySelectorAll(".vote-btn").forEach(btn => {
      btn.addEventListener("click", () => setOverall(btn.getAttribute("data-overall")));
    });
    document.getElementById("prevBtn").addEventListener("click", () => {
      if (currentPos > 0) { currentPos -= 1; render(); }
    });
    document.getElementById("nextBtn").addEventListener("click", () => {
      if (currentPos < filteredPairs.length - 1) { currentPos += 1; render(); }
    });
    document.getElementById("categoryFilter").addEventListener("change", applyFilter);
    document.getElementById("unvotedOnly").addEventListener("change", applyFilter);
    document.getElementById("reviewerInput").addEventListener("input", persist);
    document.getElementById("notesInput").addEventListener("input", e => {
      if (!filteredPairs.length) return;
      const pair = filteredPairs[currentPos];
      const v = ensureVote(pair);
      v.notes = e.target.value;
      v.updated_at_utc = new Date().toISOString();
      persist();
    });
    document.getElementById("exportJsonBtn").addEventListener("click", () => {
      const payload = buildExportPayload();
      triggerDownload("blind_eval_votes.json", JSON.stringify(payload, null, 2) + "\\n", "application/json");
    });
    document.getElementById("exportCsvBtn").addEventListener("click", exportCsv);
    document.getElementById("clearVotesBtn").addEventListener("click", () => {
      if (confirm("Reset all saved votes in this browser?")) {
        votes = {};
        persist();
        applyFilter();
      }
    });

    document.addEventListener("keydown", e => {
      const tag = (e.target && e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      const key = e.key.toLowerCase();
      if (key === "a" || key === "1") setOverall("A");
      else if (key === "t" || key === "2") setOverall("Tie");
      else if (key === "b" || key === "3") setOverall("B");
      else if (key === "f" || key === "4") setOverall("Both Fail");
      else if (e.key === "ArrowLeft" || key === "k") {
        if (currentPos > 0) { currentPos -= 1; render(); }
      } else if (e.key === "ArrowRight" || key === "j") {
        if (currentPos < filteredPairs.length - 1) { currentPos += 1; render(); }
      }
    });

    if (BOARD_META.is_mock) {
      document.getElementById("mockBadge").style.display = "inline-block";
      document.getElementById("mockNotice").classList.add("visible");
    }
    populateCategoryFilter();
    loadSaved();
    render();
  </script>
</body>
</html>
"""


def _safe_json_for_script(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def generate_blind_board(
    manifest_path: str,
    out_html_path: str,
    key_out_path: Optional[str] = None,
    salt: str = "comfy-eval-bench-v1",
    variants_filter: Optional[Sequence[str]] = None,
    embed_images: bool = True,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a self-contained blind-review HTML file and companion blind_key.json."""
    out_html_abs = os.path.abspath(out_html_path)
    html_dir = os.path.dirname(out_html_abs)
    os.makedirs(html_dir, exist_ok=True)

    if key_out_path is None:
        key_out_abs = os.path.join(html_dir, "blind_key.json")
    else:
        key_out_abs = os.path.abspath(key_out_path)
        os.makedirs(os.path.dirname(key_out_abs), exist_ok=True)

    ui_pairs, key_entries, meta = build_blind_pairs(
        manifest_path=manifest_path,
        salt=salt,
        variants_filter=variants_filter,
        embed_images=embed_images,
        html_dir=html_dir,
    )

    board_title = title or "{} — Pairwise Blind Evaluation Board".format(meta["experiment_name"])
    # Strip manifest_path and salt details only if needed; meta has zero variant names.
    public_meta = {
        "schema_version": meta["schema_version"],
        "generated_at_utc": meta["generated_at_utc"],
        "experiment_name": meta["experiment_name"],
        "salt": meta["salt"],
        "pair_count": meta["pair_count"],
        "is_mock": meta["is_mock"],
        "dimensions": meta["dimensions"],
    }

    html_content = (
        _HTML_TEMPLATE.replace("__TITLE__", board_title.replace("<", "&lt;").replace(">", "&gt;"))
        .replace("__BOARD_META_JSON__", _safe_json_for_script(public_meta))
        .replace("__PAIRS_JSON__", _safe_json_for_script(ui_pairs))
    )

    with open(out_html_abs, "w", encoding="utf-8") as handle:
        handle.write(html_content)

    key_payload = {
        "meta": meta,
        "pairs": key_entries,
    }
    with open(key_out_abs, "w", encoding="utf-8") as handle:
        json.dump(key_payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")

    return {
        "html_path": out_html_abs,
        "key_path": key_out_abs,
        "pair_count": len(ui_pairs),
        "is_mock": meta["is_mock"],
    }
