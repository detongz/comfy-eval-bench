"""Aggregate exported blind-review votes (JSON/CSV) with run manifests."""

import csv
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence

from comfy_eval_bench import EVAL_DIMENSIONS
from comfy_eval_bench.runner import load_manifest


def _normalize_choice(raw: str) -> str:
    cleaned = str(raw or "").strip().lower()
    if cleaned in ("a", "left", "left_a"):
        return "A"
    if cleaned in ("b", "right", "right_b"):
        return "B"
    if cleaned in ("tie", "draw", "equal"):
        return "Tie"
    if cleaned in ("both fail", "both_fail", "fail", "bothfail"):
        return "Both Fail"
    return ""


def load_votes(votes_path: str) -> List[Dict[str, Any]]:
    """Load exported votes from either JSON or CSV."""
    ext = os.path.splitext(votes_path)[1].lower()
    if ext == ".csv":
        rows: List[Dict[str, Any]] = []
        with open(votes_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                dims: Dict[str, str] = {}
                for dim_id, _ in EVAL_DIMENSIONS:
                    col = "dim_{}".format(dim_id)
                    if row.get(col):
                        dims[dim_id] = _normalize_choice(row[col])
                overall = _normalize_choice(row.get("overall", ""))
                if not overall:
                    continue
                rows.append(
                    {
                        "pair_id": str(row.get("pair_id", "")).strip(),
                        "case_id": str(row.get("case_id", "")).strip(),
                        "category": str(row.get("category", "")).strip(),
                        "seed": int(row["seed"]) if str(row.get("seed", "")).strip() else 0,
                        "overall": overall,
                        "dimensions": dims,
                        "notes": str(row.get("notes", "")),
                    }
                )
        return rows

    with open(votes_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_votes = payload.get("votes", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_votes, list):
        raise ValueError("Votes JSON must contain a list under 'votes' or at top level.")

    normalized: List[Dict[str, Any]] = []
    for item in raw_votes:
        if not isinstance(item, dict):
            continue
        overall = _normalize_choice(item.get("overall", ""))
        if not overall:
            continue
        dims_in = item.get("dimensions", {})
        dims_out: Dict[str, str] = {}
        if isinstance(dims_in, dict):
            for k, v in dims_in.items():
                norm_v = _normalize_choice(v)
                if norm_v:
                    dims_out[str(k)] = norm_v
        normalized.append(
            {
                "pair_id": str(item.get("pair_id", "")).strip(),
                "case_id": str(item.get("case_id", "")).strip(),
                "category": str(item.get("category", "")).strip(),
                "seed": int(item.get("seed", 0)),
                "overall": overall,
                "dimensions": dims_out,
                "notes": str(item.get("notes", "")),
            }
        )
    return normalized


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(ordered[lo], 2)
    frac = rank - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _new_tally() -> Dict[str, int]:
    return {"wins": 0, "losses": 0, "ties": 0, "both_fail": 0, "total": 0}


def _record_outcome(
    bucket: Dict[str, Dict[str, int]],
    left_variant: str,
    right_variant: str,
    choice: str,
) -> None:
    left_t = bucket.setdefault(left_variant, _new_tally())
    right_t = bucket.setdefault(right_variant, _new_tally())
    left_t["total"] += 1
    right_t["total"] += 1
    if choice == "A":
        left_t["wins"] += 1
        right_t["losses"] += 1
    elif choice == "B":
        right_t["wins"] += 1
        left_t["losses"] += 1
    elif choice == "Tie":
        left_t["ties"] += 1
        right_t["ties"] += 1
    elif choice == "Both Fail":
        left_t["both_fail"] += 1
        right_t["both_fail"] += 1


def _enrich_tallies(bucket: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, Any]]:
    enriched: Dict[str, Dict[str, Any]] = {}
    for variant, t in sorted(bucket.items()):
        total = t["total"]
        win_rate = round((100.0 * t["wins"]) / total, 1) if total else 0.0
        non_loss_rate = round((100.0 * (t["wins"] + t["ties"])) / total, 1) if total else 0.0
        both_fail_rate = round((100.0 * t["both_fail"]) / total, 1) if total else 0.0
        enriched[variant] = {
            "wins": t["wins"],
            "losses": t["losses"],
            "ties": t["ties"],
            "both_fail": t["both_fail"],
            "total": total,
            "win_rate_pct": win_rate,
            "non_loss_rate_pct": non_loss_rate,
            "both_fail_rate_pct": both_fail_rate,
            "net_wins": t["wins"] - t["losses"],
        }
    return enriched


def summarize_results(
    votes_path: str,
    key_path: str,
    manifest_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Join blinded votes with blind_key.json and manifest.jsonl into structured metrics."""
    with open(key_path, "r", encoding="utf-8") as handle:
        key_payload = json.load(handle)

    key_meta = key_payload.get("meta", {})
    pairs_by_id: Dict[str, Dict[str, Any]] = {
        str(p["pair_id"]): p for p in key_payload.get("pairs", [])
    }
    votes = load_votes(votes_path)

    overall_tally: Dict[str, Dict[str, int]] = {}
    by_category_raw: Dict[str, Dict[str, Dict[str, int]]] = {}
    by_dimension_raw: Dict[str, Dict[str, Dict[str, int]]] = {}
    matched_votes = 0
    unmatched_pair_ids: List[str] = []

    for vote in votes:
        pair_id = vote["pair_id"]
        mapping = pairs_by_id.get(pair_id)
        if not mapping:
            unmatched_pair_ids.append(pair_id)
            continue
        matched_votes += 1
        left_v = str(mapping["left_variant"])
        right_v = str(mapping["right_variant"])
        category = str(mapping.get("category") or vote.get("category") or "unknown")

        _record_outcome(overall_tally, left_v, right_v, vote["overall"])
        cat_bucket = by_category_raw.setdefault(category, {})
        _record_outcome(cat_bucket, left_v, right_v, vote["overall"])

        for dim_id, dim_choice in vote.get("dimensions", {}).items():
            if not dim_choice:
                continue
            dim_bucket = by_dimension_raw.setdefault(dim_id, {})
            _record_outcome(dim_bucket, left_v, right_v, dim_choice)

    # Collect runtime latency & VRAM metrics from manifest if provided (or from key_meta).
    resolved_manifest = manifest_path or key_meta.get("manifest_path")
    latency_by_variant: Dict[str, List[float]] = {}
    vram_by_variant: Dict[str, List[float]] = {}
    modes_seen = set()

    if resolved_manifest and os.path.exists(resolved_manifest):
        for rec in load_manifest(resolved_manifest):
            if rec.get("status") != "succeeded":
                continue
            vid = str(rec["variant_id"])
            modes_seen.add(str(rec.get("mode", "live")))
            if rec.get("latency_ms") is not None:
                latency_by_variant.setdefault(vid, []).append(float(rec["latency_ms"]))
            vram = rec.get("vram")
            if isinstance(vram, dict) and vram.get("peak_vram_mb") is not None:
                vram_by_variant.setdefault(vid, []).append(float(vram["peak_vram_mb"]))
    elif key_meta.get("is_mock"):
        modes_seen.add("mock")

    runtime_stats: Dict[str, Dict[str, Any]] = {}
    all_runtime_variants = sorted(
        set(overall_tally.keys()) | set(latency_by_variant.keys())
    )
    for vid in all_runtime_variants:
        lats = latency_by_variant.get(vid, [])
        vrams = vram_by_variant.get(vid, [])
        runtime_stats[vid] = {
            "samples": len(lats),
            "mean_latency_ms": round(sum(lats) / len(lats), 2) if lats else None,
            "p50_latency_ms": _percentile(lats, 50.0),
            "p95_latency_ms": _percentile(lats, 95.0),
            "peak_vram_mb_max": round(max(vrams), 2) if vrams else None,
        }

    return {
        "experiment_name": key_meta.get("experiment_name", "comfy-eval-bench"),
        "mode": "mock (synthetic)" if "mock" in modes_seen else "live",
        "is_mock": "mock" in modes_seen,
        "total_pairs_in_board": len(pairs_by_id),
        "matched_votes": matched_votes,
        "unmatched_pair_ids": unmatched_pair_ids,
        "overall": _enrich_tallies(overall_tally),
        "by_category": {
            cat: _enrich_tallies(bucket) for cat, bucket in sorted(by_category_raw.items())
        },
        "by_dimension": {
            dim_id: _enrich_tallies(bucket)
            for dim_id, bucket in sorted(by_dimension_raw.items())
        },
        "runtime": runtime_stats,
    }


def _fmt_num(val: Optional[float], suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return "{:.1f}{}".format(float(val), suffix)


def render_summary_markdown(summary: Dict[str, Any]) -> str:
    """Format aggregated evaluation summary as a readable Markdown report."""
    lines: List[str] = []
    lines.append("# Evaluation Summary: {}".format(summary["experiment_name"]))
    lines.append("")
    lines.append(
        "- **Mode**: `{}`".format(summary["mode"])
    )
    lines.append(
        "- **Votes matched**: {} / {} pairs".format(
            summary["matched_votes"], summary["total_pairs_in_board"]
        )
    )
    if summary.get("is_mock"):
        lines.append(
            "- **Notice**: Numbers below come from `--mock` synthetic samples and are for pipeline verification only."
        )
    lines.append("")

    lines.append("## Overall Pairwise Win Rate & Latency")
    lines.append("")
    lines.append(
        "| Variant | Wins | Losses | Ties | Both Fail | Win Rate | Non-Loss Rate | Mean Latency | P95 Latency | Peak VRAM |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    overall = summary.get("overall", {})
    runtime = summary.get("runtime", {})
    for variant, stats in sorted(
        overall.items(), key=lambda kv: (-kv[1]["win_rate_pct"], -kv[1]["net_wins"], kv[0])
    ):
        rt = runtime.get(variant, {})
        lines.append(
            "| `{}` | {} | {} | {} | {} | {:.1f}% | {:.1f}% | {} | {} | {} |".format(
                variant,
                stats["wins"],
                stats["losses"],
                stats["ties"],
                stats["both_fail"],
                stats["win_rate_pct"],
                stats["non_loss_rate_pct"],
                _fmt_num(rt.get("mean_latency_ms"), " ms"),
                _fmt_num(rt.get("p95_latency_ms"), " ms"),
                _fmt_num(rt.get("peak_vram_mb_max"), " MB"),
            )
        )
    lines.append("")

    by_category = summary.get("by_category", {})
    if by_category:
        lines.append("## Breakdown by Category")
        lines.append("")
        lines.append("| Category | Variant | Wins | Losses | Ties | Both Fail | Win Rate |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for cat, variants in by_category.items():
            for vid, stats in sorted(variants.items()):
                lines.append(
                    "| `{}` | `{}` | {} | {} | {} | {} | {:.1f}% |".format(
                        cat,
                        vid,
                        stats["wins"],
                        stats["losses"],
                        stats["ties"],
                        stats["both_fail"],
                        stats["win_rate_pct"],
                    )
                )
        lines.append("")

    by_dim = summary.get("by_dimension", {})
    if by_dim:
        dim_labels = dict(EVAL_DIMENSIONS)
        lines.append("## Breakdown by Rubric Dimension")
        lines.append("")
        lines.append("| Dimension | Variant | Wins | Losses | Ties | Both Fail | Win Rate |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for dim_id, variants in by_dim.items():
            label = dim_labels.get(dim_id, dim_id)
            for vid, stats in sorted(variants.items()):
                lines.append(
                    "| {} | `{}` | {} | {} | {} | {} | {:.1f}% |".format(
                        label,
                        vid,
                        stats["wins"],
                        stats["losses"],
                        stats["ties"],
                        stats["both_fail"],
                        stats["win_rate_pct"],
                    )
                )
        lines.append("")

    return "\n".join(lines)
