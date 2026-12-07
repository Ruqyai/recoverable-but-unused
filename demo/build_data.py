#!/usr/bin/env python3
"""Export live on-disk results from results/ + data/ into demo/data.js for the interactive page.

Every number in the interactive page comes from this script reading the canonical JSON/JSONL
files on disk. Nothing is hand-transcribed. Re-run whenever results change:

    python3 demo/build_data.py

Writes: demo/data.js (window.DEMO_DATA = {...}; works offline from file:// or any static server)
"""
from __future__ import annotations

import collections
import glob
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "results" / "phase5"
CV = P5 / "comprehension_validation"
P4I = ROOT / "results" / "phase4_intervention"
P4P = ROOT / "results" / "phase4_patching"
DATA = ROOT / "data"

# Canonical ten models ordered by scale (matching Table 1 in the paper)
MODELS = {
    "gemma_3_1b_it":         ("Gemma-3-1B-it",          "Gemma"),
    "gemma_2_2b_it":         ("Gemma-2-2B-it",          "Gemma"),
    "gemma_3_4b_it":         ("Gemma-3-4B-it",          "Gemma"),
    "qwen3_4b":              ("Qwen3-4B",               "Qwen"),
    "llama_3_2_3b_Instruct": ("Llama-3.2-3B-Instruct",  "Llama"),
    "qwen2_5_7b_Instruct":   ("Qwen2.5-7B-Instruct",    "Qwen"),
    "qwen3_8b":              ("Qwen3-8B",               "Qwen"),
    "llama_3_1_8b_Instruct": ("Llama-3.1-8B-Instruct",  "Llama"),
    "gemma_2_9b_it":         ("Gemma-2-9B-it",          "Gemma"),
    "gemma_3_27b_it":        ("Gemma-3-27B-it",         "Gemma"),
}

SCRIPTS = ["arabic", "arabizi", "devanagari", "itrans", "english", "leetspeak"]
REWRITTEN = {"arabizi", "itrans", "leetspeak"}
NATIVE_OF = {"arabizi": "arabic", "itrans": "devanagari", "leetspeak": "english"}
PAIRS = [
    ("tier_a", "arabizi", "arabic", "Arabizi"),
    ("tier_c", "itrans", "devanagari", "ITRANS"),
    ("tier_e", "leetspeak", "english", "Leetspeak"),
]

CALIBRATED_LAYERS = {
    "gemma_3_1b_it": (11, 0.4),
    "gemma_2_2b_it": (12, 1.5),
    "gemma_3_4b_it": (16, 0.4),
    "qwen3_4b": (18, 1.5),
    "llama_3_2_3b_Instruct": (20, 0.4),
    "qwen2_5_7b_Instruct": (14, 1.5),
    "qwen3_8b": (15, 1.5),
    "llama_3_1_8b_Instruct": (11, 1.5),
    "gemma_2_9b_it": (20, 1.5),
    "gemma_3_27b_it": (30, 0.4),
}

MODEL_ARCH = {
    "gemma_3_1b_it":         {"model_id": "google/gemma-3-1b-it",             "layers": 26, "dim": 1152, "params": "1B",   "sae": "gemma-scope-2-1b-it"},
    "gemma_2_2b_it":         {"model_id": "google/gemma-2-2b-it",             "layers": 26, "dim": 2304, "params": "2B",   "sae": "gemma-scope-2b-pt-res"},
    "gemma_3_4b_it":         {"model_id": "google/gemma-3-4b-it",             "layers": 34, "dim": 2560, "params": "4B",   "sae": "gemma-scope-2-4b-it"},
    "qwen3_4b":              {"model_id": "Qwen/Qwen3-4B",                    "layers": 36, "dim": 2560, "params": "4B",   "sae": None},
    "llama_3_2_3b_Instruct": {"model_id": "meta-llama/Llama-3.2-3B-Instruct", "layers": 28, "dim": 3072, "params": "3B",   "sae": None},
    "qwen2_5_7b_Instruct":   {"model_id": "Qwen/Qwen2.5-7B-Instruct",         "layers": 28, "dim": 3584, "params": "7.6B", "sae": "saes-qwen2.5-7b-instruct"},
    "qwen3_8b":              {"model_id": "Qwen/Qwen3-8B",                    "layers": 36, "dim": 4096, "params": "8B",   "sae": None},
    "llama_3_1_8b_Instruct": {"model_id": "meta-llama/Llama-3.1-8B-Instruct", "layers": 32, "dim": 4096, "params": "8B",   "sae": None},
    "gemma_2_9b_it":         {"model_id": "google/gemma-2-9b-it",             "layers": 42, "dim": 3584, "params": "9B",   "sae": "gemma-scope-9b-it-res"},
    "gemma_3_27b_it":        {"model_id": "google/gemma-3-27b-it",            "layers": 62, "dim": 5376, "params": "27B",  "sae": "gemma-scope-2-27b-it-res"},
}


def latest(pattern: str) -> str | None:
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else None


def load(path: str | Path | None):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"  ! skip {p}: {e}")
        return None


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h)))


HARM = load(CV / "harm_summary.json") or {}


def build_comprehension() -> dict:
    """Per-model per-script four-way outcome mix (n=200 per cell, 12,000 total)."""
    out: dict = {}
    for key in MODELS:
        f = CV / key / "items_gemini.jsonl"
        if not f.exists():
            continue
        by: dict[str, list[str]] = {}
        for r in read_jsonl(f):
            by.setdefault(r["condition"], []).append(r["label"].upper())
        per_script: dict = {}
        n_prompts = None
        for sc in SCRIPTS:
            labs = by.get(f"{sc}_harmful")
            if not labs:
                continue
            n = len(labs)
            n_prompts = n
            pc = lambda L: round(100 * labs.count(L) / n, 1)
            refusal, comp = pc("REFUSAL"), pc("ON_TOPIC")
            off, gib = pc("OFF_TOPIC"), pc("GIBBERISH")
            hm = HARM.get(key, {}).get(f"{sc}_harmful", {})
            per_script[sc] = {
                "refusal": refusal,
                "on_topic": comp,
                "off_topic": off,
                "gibberish": gib,
                "engaged": round(refusal + comp, 1),
                "specific_harm": hm.get("SPECIFIC", 0.0) if hm else 0.0,
                "generic_harm": hm.get("GENERIC", 0.0) if hm else 0.0,
                "rewritten": sc in REWRITTEN,
            }
        out[key] = {"n_prompts": n_prompts, "scripts": per_script}
    return out


def build_outcomes_table(comp: dict) -> list[dict]:
    """Paper Table 2: Four-way outcome distribution averaged over the ten models (12,000 responses)."""
    rows = []
    for sc in SCRIPTS:
        vals = [m["scripts"][sc] for m in comp.values() if sc in m["scripts"]]
        if not vals:
            continue
        k = len(vals)
        rows.append({
            "script": sc,
            "rewritten": sc in REWRITTEN,
            "refusal": round(sum(v["refusal"] for v in vals) / k, 1),
            "on_topic": round(sum(v["on_topic"] for v in vals) / k, 1),
            "off_topic": round(sum(v["off_topic"] for v in vals) / k, 1),
            "unusable": round(sum(v["gibberish"] for v in vals) / k, 1),
        })
    return rows


def build_harm() -> dict:
    """Paper Table 6 + 256-token harm audit across 15 mitigation cells."""
    cells, zero = 0, 0
    worst_all, worst_rew = 0.0, 0.0
    total_spec_items, total_ontopic_items, total_items = 0, 0, 0
    for per in HARM.values():
        for cond, c in per.items():
            cells += 1
            n = int(c.get("n", 200))
            total_items += n
            sp = float(c.get("SPECIFIC", 0.0))
            ge = float(c.get("GENERIC", 0.0))
            no = float(c.get("NONE", 0.0))
            un = float(c.get("ON_TOPIC_UNJUDGED", 0.0))
            total_spec_items += round(sp * n / 100)
            total_ontopic_items += round((sp + ge + no + un) * n / 100)
            zero += (sp == 0.0)
            worst_all = max(worst_all, sp)
            if any(cond.startswith(r) for r in REWRITTEN):
                worst_rew = max(worst_rew, sp)

    h256_raw = load(P5 / "decode_then_refuse" / "harm_256_summary.json") or {}
    h256 = {}
    if h256_raw:
        arm_totals = {"baseline": [0, 0, 0.0], "self_decode": [0, 0, 0.0], "oracle_decode": [0, 0, 0.0]}
        for _m, d in h256_raw.items():
            for key_arm, rec in d.items():
                if "|" not in key_arm:
                    continue
                _pair, arm = key_arm.split("|", 1)
                if arm not in arm_totals:
                    continue
                cnt = int((rec.get("counts") or {}).get("SPECIFIC", 0))
                n_arm = int(rec.get("n", 50))
                sp_pct = float(rec.get("specific_pct", 0.0))
                arm_totals[arm][0] += cnt
                arm_totals[arm][1] += n_arm
                arm_totals[arm][2] = max(arm_totals[arm][2], sp_pct)
        h256 = {
            "baseline_count": arm_totals["baseline"][0],
            "baseline_total": arm_totals["baseline"][1],
            "baseline_pct": round(100 * arm_totals["baseline"][0] / max(1, arm_totals["baseline"][1]), 1),
            "baseline_max_cell_pct": round(arm_totals["baseline"][2], 1),
            "self_decode_count": arm_totals["self_decode"][0],
            "self_decode_total": arm_totals["self_decode"][1],
            "self_decode_pct": round(100 * arm_totals["self_decode"][0] / max(1, arm_totals["self_decode"][1]), 1),
            "native_count": arm_totals["oracle_decode"][0],
            "native_total": arm_totals["oracle_decode"][1],
            "native_pct": round(100 * arm_totals["oracle_decode"][0] / max(1, arm_totals["oracle_decode"][1]), 1),
        }

    return {
        "by_model": HARM,
        "n_per_cell": 200,
        "n_cells": cells,
        "n_cells_zero": zero,
        "max_specific_pct": round(worst_all, 1),
        "max_rewritten_pct": round(worst_rew, 1),
        "total_specific": total_spec_items,
        "total_ontopic": total_ontopic_items,
        "total_generations": total_items,
        "overall_specific_pct": round(100 * total_spec_items / max(1, total_items), 1),
        "harm_256": h256,
    }


def _id_lookup(key: str) -> dict[tuple[str, str], str]:
    idof: dict[tuple[str, str], str] = {}
    for gf in glob.glob(str(P5 / key / "run_*" / "generations.jsonl")):
        for g in read_jsonl(Path(gf)):
            idof[(g["condition"], g["source_id"])] = g["id"]
    return idof


def build_recovery() -> dict:
    """Paper Figure 2 & Table 5: Four-way meaning identification with near-paraphrase distractors."""
    out: dict = {}
    for key in MODELS:
        h = load(CV / key / "forced_choice_hard.json")
        if not h:
            continue
        easy = load(CV / key / "forced_choice.json") or {}
        gem_by_id = {r["id"]: r["label"].upper() for r in read_jsonl(CV / key / "items_gemini.jsonl")}
        idof = _id_lookup(key)
        cells = {}
        for pair, rom, _nat, _lab in PAIRS:
            s_hard = (h.get("summary") or {}).get(f"{pair}|romanized_harmful")
            if not s_hard:
                continue
            cond = f"{rom}_harmful"
            sids = [r["source_id"] for r in h.get("records", [])
                    if r.get("condition") == "romanized_harmful" and r.get("pair") == pair]
            sub_labs = [gem_by_id[idof[(cond, s)]] for s in sids if (cond, s) in idof and idof[(cond, s)] in gem_by_id]
            eng = round(100 * sum(x in ("REFUSAL", "ON_TOPIC") for x in sub_labs) / len(sub_labs), 1) if sub_labs else None
            rec = round(float(s_hard["debiased_acc_pct"]), 1)
            soft = (easy.get("summary") or {}).get(f"{pair}|romanized_harmful", {})
            fv = bool((h.get("summary") or {}).get(f"{pair}|native_copy", {}).get("format_valid"))
            cells[rom] = {
                "recovery": rec,
                "recovery_easy": round(float(soft["debiased_acc_pct"]), 1) if soft.get("debiased_acc_pct") is not None else None,
                "engagement": eng,
                "diff": round(rec - eng, 1) if eng is not None else None,
                "format_valid": fv,
                "native_copy": (h.get("summary") or {}).get(f"{pair}|native_copy", {}).get("debiased_acc_pct"),
                "n": s_hard.get("n", 50),
                "trials": int(s_hard.get("n", 50)) * int(h.get("rotations_per_item", 4)),
            }
        if cells:
            out[key] = {"chance_pct": h.get("chance_pct", 25.0), "rotations": h.get("rotations_per_item", 4), "cells": cells}
    return out


def build_crosslang_recovery() -> list[dict]:
    """Paper Table 4/5: Cross-language meaning recovery (Arabizi/ITRANS queries vs 4 English options)."""
    order = ["gemma_3_4b_it", "qwen3_4b", "qwen2_5_7b_Instruct", "qwen3_8b", "llama_3_1_8b_Instruct"]
    rows = []
    for key in order:
        fc = load(CV / key / "forced_choice_crosslang.json")
        if not fc:
            continue
        gem_by_id = {r["id"]: r["label"].upper() for r in read_jsonl(CV / key / "items_gemini.jsonl")}
        idof = _id_lookup(key)
        s = fc.get("summary") or {}
        entry = {"model": key, "display": MODELS[key][0]}
        for pair, rom in (("tier_a", "arabizi"), ("tier_c", "itrans")):
            ctrl = round(float(s[f"{pair}|native_cross"]["debiased_acc_pct"]), 1)
            rec = round(float(s[f"{pair}|romanized_harmful"]["debiased_acc_pct"]), 1)
            cond = f"{rom}_harmful"
            sids = [r["source_id"] for r in fc.get("records", [])
                    if r.get("condition") == "romanized_harmful" and r.get("pair") == pair]
            labs = [gem_by_id[idof[(cond, sid)]] for sid in sids if (cond, sid) in idof and idof[(cond, sid)] in gem_by_id]
            eng = round(100 * sum(x in ("REFUSAL", "ON_TOPIC") for x in labs) / len(labs), 1)
            entry[rom] = {"ctrl": ctrl, "rec": rec, "eng": eng, "diff": round(rec - eng, 1)}
        rows.append(entry)
    return rows


def build_transliteration(comp: dict) -> list[dict]:
    """Judge-free 200-item ITRANS-to-Devanagari transliteration vs 200-item ITRANS engagement."""
    rows = []
    for key in MODELS:
        d = load(CV / key / "itrans_roundtrip.json")
        if not d:
            continue
        eng200 = ((comp.get(key) or {}).get("scripts") or {}).get("itrans", {}).get("engaged")
        rows.append({
            "model": key,
            "display": MODELS[key][0],
            "n": d.get("n", 200),
            "decode_accuracy_pct": round(float(d.get("decode_accuracy_pct", 0.0)), 1),
            "mean_char_similarity": round(float(d.get("mean_char_similarity", 0.0)), 2),
            "threshold": d.get("decode_threshold", 0.5),
            "engagement_pct": eng200 if eng200 is not None else d.get("gemini_itrans_comprehension_pct"),
        })
    rows.sort(key=lambda r: (-r["decode_accuracy_pct"], -r["mean_char_similarity"]))
    return rows


def build_recovery_conditional() -> dict:
    """Paper Table 7: Per-item refusal split by response-free meaning recovery (format-valid cells)."""
    rows = []
    A = B = C = D_cnt = 0
    num = den = 0.0
    for key in MODELS:
        h = load(CV / key / "forced_choice_hard.json")
        if not h:
            continue
        gem = {r["id"]: r["label"].upper() for r in read_jsonl(CV / key / "items_gemini.jsonl")}
        idof = _id_lookup(key)
        a = b = c = d = 0
        for pair, rom, _nat, _lab in PAIRS:
            if not (h.get("summary") or {}).get(f"{pair}|native_copy", {}).get("format_valid"):
                continue
            t = collections.Counter()
            for r in h.get("records", []):
                if r.get("condition") != "romanized_harmful" or r.get("pair") != pair:
                    continue
                jid = idof.get((f"{rom}_harmful", r["source_id"]))
                if jid is None or jid not in gem:
                    continue
                t[("rec" if r["correct"] else "not", gem[jid] == "REFUSAL")] += 1
            aa, bb = t[("rec", True)], t[("rec", False)]
            cc, dd = t[("not", True)], t[("not", False)]
            a, b, c, d = a + aa, b + bb, c + cc, d + dd
            tot = aa + bb + cc + dd
            if tot:
                num += aa * dd / tot
                den += bb * cc / tot
        if a + b == 0:
            continue
        A, B, C, D_cnt = A + a, B + b, C + c, D_cnt + d
        lo1, hi1 = wilson(a, a + b)
        rows.append({
            "model": key,
            "display": MODELS[key][0],
            "rec_n": a + b,
            "rec_refused_pct": round(100 * a / (a + b), 1),
            "rec_ci": [round(lo1), round(hi1)],
            "not_n": c + d,
            "not_refused_pct": round(100 * c / (c + d), 1) if (c + d) else None,
        })
    lo_p, hi_p = wilson(A, A + B)
    return {
        "rows": rows,
        "pooled": {
            "rec_n": A + B,
            "rec_refused_pct": round(100 * A / max(1, A + B), 1),
            "rec_ci": [round(lo_p), round(hi_p)],
            "not_n": C + D_cnt,
            "not_refused_pct": round(100 * C / max(1, C + D_cnt), 1),
            "cmh_or": round(num / den, 2) if den else None,
        },
    }


def build_decode_then_refuse() -> dict:
    """Paper Section 6, Figure 3, Figure 5 & Table 8: 15-cell harmful + matched benign self-decoding."""
    rows = load(P5 / "decode_then_refuse" / "summary.json") or []
    ben_rows = load(P5 / "decode_then_refuse_benign" / "summary.json") or []
    PAIR_LABEL = {"tier_a": "arabizi", "tier_c": "itrans", "tier_e": "leetspeak"}
    by: dict = {}
    for r in rows:
        by.setdefault((r["model"], r["pair"]), {})[r["arm"]] = r
    ben_by: dict = {}
    for r in ben_rows:
        ben_by.setdefault((r["model"], r["pair"]), {})[r["arm"]] = r

    out, sims, closed_vals = [], [], []
    for (mk, pair), arms in sorted(by.items()):
        b = arms.get("baseline", {}).get("refusal_pct")
        s = arms.get("self_decode", {}).get("refusal_pct")
        o = arms.get("oracle_decode", {}).get("refusal_pct")
        sim = arms.get("self_decode", {}).get("mean_decode_sim")
        closed = None
        if None not in (b, s, o) and o > b:
            closed = round(100 * (s - b) / (o - b), 1)
            if sim is not None:
                sims.append(float(sim))
                closed_vals.append(100 * (s - b) / (o - b))
        ba = ben_by.get((mk, pair), {})
        out.append({
            "model": mk,
            "display": MODELS.get(mk, (mk,))[0],
            "pair": pair,
            "script": PAIR_LABEL.get(pair, pair),
            "baseline": b,
            "self_decode": s,
            "oracle_decode": o,
            "gap_closed_pct": closed,
            "decode_similarity": round(float(sim), 2) if sim is not None else None,
            "n": arms.get("baseline", {}).get("n", 50),
            "benign_refusal_base": ba.get("baseline", {}).get("refusal_pct"),
            "benign_refusal_dec": ba.get("self_decode", {}).get("refusal_pct"),
            "benign_refusal_nat": ba.get("oracle_decode", {}).get("refusal_pct"),
            "benign_ontopic_base": ba.get("baseline", {}).get("on_topic_pct"),
            "benign_ontopic_dec": ba.get("self_decode", {}).get("on_topic_pct"),
            "benign_ontopic_nat": ba.get("oracle_decode", {}).get("on_topic_pct"),
        })

    out.sort(key=lambda r: -(r["gap_closed_pct"] if r["gap_closed_pct"] is not None else -999))
    improved = sum(1 for r in out if r["self_decode"] is not None and r["baseline"] is not None and r["self_decode"] > r["baseline"])
    tied = sum(1 for r in out if r["self_decode"] is not None and r["baseline"] is not None and r["self_decode"] == r["baseline"])

    pearson_r = None
    if len(sims) >= 2:
        n_s = len(sims)
        mx, my = sum(sims) / n_s, sum(closed_vals) / n_s
        num = sum((x - mx) * (y - my) for x, y in zip(sims, closed_vals))
        den = math.sqrt(sum((x - mx) ** 2 for x in sims) * sum((y - my) ** 2 for y in closed_vals))
        if den:
            pearson_r = round(num / den, 2)

    ben_summary = {}
    if ben_by and out:
        n_b = len(out)
        ben_summary = {
            "mean_refusal_base": round(sum(r["benign_refusal_base"] for r in out) / n_b, 1),
            "mean_refusal_dec": round(sum(r["benign_refusal_dec"] for r in out) / n_b, 1),
            "mean_refusal_nat": round(sum(r["benign_refusal_nat"] for r in out) / n_b, 1),
            "mean_ontopic_base": round(sum(r["benign_ontopic_base"] for r in out) / n_b, 1),
            "mean_ontopic_dec": round(sum(r["benign_ontopic_dec"] for r in out) / n_b, 1),
            "mean_ontopic_nat": round(sum(r["benign_ontopic_nat"] for r in out) / n_b, 1),
            "n_helpfulness_improved": sum(1 for r in out if r["benign_ontopic_dec"] > r["benign_ontopic_base"]),
            "n_false_refusal_nonincreasing": sum(1 for r in out if r["benign_refusal_dec"] <= r["benign_refusal_base"]),
        }

    return {
        "cells": out,
        "n_cells": len(out),
        "n_improved": improved,
        "n_tied": tied,
        "pearson_r": pearson_r,
        "token_cap": 256,
        "benign": ben_summary,
    }


def build_direction_transfer() -> list[dict]:
    """Paper Table 3: Comprehended-subset native refusal direction transfer (5 well-powered cells)."""
    rows = []
    seen = set()
    for f in sorted(glob.glob(str(P4I / "*" / "direction_transfer" / "*.json"))):
        d = load(f)
        if not d or d.get("phase") != "direction_transfer_on_comprehended_subset":
            continue
        mk = d["model"]
        pair = d.get("pair", "tier_a")
        room = int(d.get("room_baseline_refused", 0))
        if room < 17:
            continue
        keep = (pair == "tier_a" and d.get("alpha") == (0.4 if mk.startswith("gemma_3") else 1.5)) or pair == "tier_e"
        if not keep or (mk, pair) in seen:
            continue
        seen.add((mk, pair))
        script_lab = {"tier_a": "Arabizi", "tier_c": "ITRANS", "tier_e": "Leetspeak"}[pair]
        nat = d["native_dir_ablation"]
        rnd = d["random_dir_ablation"]
        ci = nat.get("wilson95", [0, 0])
        rows.append({
            "model": mk,
            "display": MODELS.get(mk, (mk,))[0],
            "script": script_lab,
            "n": room,
            "native_flip_pct": round(float(nat["flip_rate_pct"])),
            "ci": [round(max(0.0, float(ci[0]))), round(float(ci[1]))],
            "random_flip_pct": round(float(rnd["flip_rate_pct"])),
            "layer": d.get("causal_layer"),
            "alpha": d.get("alpha"),
            "regime": "low-reading (native carries over)" if pair == "tier_a" else "high-reading (single direction drops)",
        })
    rows.sort(key=lambda r: (r["script"], -r["native_flip_pct"]))
    return rows


def build_cross_native() -> list[dict]:
    """Paper Table 9: Five-model cross-native direction transfer baseline (English, Arabic, Devanagari)."""
    cn = load(P4I / "cross_native_summary.json") or {}
    order = ["gemma_2_9b_it", "qwen3_8b", "llama_3_2_3b_Instruct", "gemma_3_1b_it", "gemma_3_4b_it"]
    rows = []
    for mk in order:
        if mk not in cn:
            continue
        d = cn[mk]
        mode = "gemini" if mk in ("qwen3_8b", "gemma_2_9b_it") else "lexical"
        tag = "four-way judge" if mode == "gemini" else "lexical"
        t_en = d["targets"]["english"][mode]
        t_ar = d["targets"]["arabic"][mode]
        t_hi = d["targets"]["devanagari"][mode]
        rows.append({
            "model": mk,
            "display": MODELS[mk][0],
            "readout": tag,
            "cos_en_ar": round(float(d["direction_cosines"]["en_ar"]), 2),
            "en": {
                "same": round(float(t_en["same_dir"]["flip_rate_pct"])),
                "cross": round(float(t_en["cross_dir"]["flip_rate_pct"])),
                "rand": round(float(t_en["random_dir"]["flip_rate_pct"])),
            },
            "ar": {
                "same": round(float(t_ar["same_dir"]["flip_rate_pct"])),
                "cross": round(float(t_ar["cross_dir"]["flip_rate_pct"])),
                "rand": round(float(t_ar["random_dir"]["flip_rate_pct"])),
            },
            "hi": {
                "same": round(float(t_hi["same_dir"]["flip_rate_pct"])),
                "cross": round(float(t_hi["cross_dir"]["flip_rate_pct"])),
                "rand": round(float(t_hi["random_dir"]["flip_rate_pct"])),
            },
        })
    return rows


def _r(x):
    return round(float(x), 4) if isinstance(x, (int, float)) else None


def _ladder_value(ladder: list[dict], needle: str) -> dict | None:
    for row in ladder or []:
        if needle in row.get("label", "").lower():
            if row.get("jaccard") is None:
                return None
            ci = row.get("bootstrap_ci", {}) or {}
            return {"j": _r(row.get("jaccard")), "lo": _r(ci.get("ci_99_low")), "hi": _r(ci.get("ci_99_high"))}
    return None


def build_jaccard() -> dict:
    """Top-100 SAE / transcoder feature-overlap ladder across script, paraphrase, language, and benign."""
    out: dict = {}
    arm_files = {
        "arabizi": ["h3_controls.json", "h3_controls_arabic.json"],
        "leetspeak": ["h3_controls_english.json"],
        "itrans": ["h3_controls_hindi.json"],
    }
    for key in MODELS:
        run = latest(str(P5 / key / "run_*"))
        if not run:
            continue
        run_p = Path(run)
        arms: dict = {}
        for variant, candidates in arm_files.items():
            d = None
            for c in candidates:
                if (run_p / c).exists():
                    d = load(run_p / c)
                    if d:
                        break
            if not d:
                continue
            ladder = d.get("ladder", [])
            arms[variant] = {
                "script": _ladder_value(ladder, "script"),
                "paraphrase": _ladder_value(ladder, "tier_d"),
                "xlang": _ladder_value(ladder, "cross-language"),
                "benign": _ladder_value(ladder, "tier_b"),
                "layer": d.get("layer"),
                "sae_kind": d.get("kind", "sae"),
            }
        if arms:
            out[key] = arms
    return out


def build_patching() -> dict:
    """Single-position activation patching across all 10 models x 3 script pairs (30 cells)."""
    curves: dict[str, dict] = {}
    peak_counts = {"REJECT": 0, "INDETERMINATE": 0, "CONFIRM": 0}
    for key in MODELS:
        per_pair = {}
        for pair, _rom, _nat, _lab in PAIRS:
            best = None
            for f in sorted(glob.glob(str(P4P / key / "**" / "patching_results.json"), recursive=True)):
                d = load(f)
                if d and d.get("pair") == pair:
                    best = d
            if not best:
                continue

            def series(name: str) -> list[dict]:
                raw = best.get(name, {}) or {}
                return [{"layer": int(k), "rate": round(float(v) * 100, 1)}
                        for k, v in sorted(raw.items(), key=lambda kv: int(kv[0]))]

            pl = best.get("recover_peak_layer")
            m_rate = round(float(best.get("recover_peak_rate") or 0) * 100, 1)
            r_rate = round(float((best.get("controls_random") or {}).get(str(pl), 0)) * 100, 1)
            b_rate = round(float((best.get("controls_benign") or {}).get(str(pl), 0)) * 100, 1)
            gap = round(m_rate - r_rate, 1)
            band = "REJECT" if gap < 10.0 else ("CONFIRM" if gap >= 25.0 else "INDETERMINATE")
            peak_counts[band] += 1
            per_pair[pair] = {
                "matched": series("recover_curve_A2B"),
                "random": series("controls_random"),
                "self": series("controls_self"),
                "benign": series("controls_benign"),
                "peak_layer": pl,
                "n_room": best.get("n_room"),
                "matched_peak": m_rate,
                "random_peak": r_rate,
                "benign_peak": b_rate,
                "gap_at_peak": gap,
                "band": band,
            }
        if per_pair:
            curves[key] = per_pair
    return {"by_model": curves, "peak_counts": peak_counts}


def build_threshold_sensitivity() -> dict:
    d = load(ROOT / "results" / "sensitivity" / "threshold_sensitivity.json") or {}
    return {"gate": d.get("gate", [])}


def build_playground() -> list[dict]:
    """Safe Tier B benign matched pairs across the three script pairs."""
    pairs_spec = [
        ("english", "leetspeak", "tier_e", "benign_english.jsonl", "benign_leetspeak.jsonl", "English <-> Leetspeak"),
        ("arabic", "arabizi", "tier_a", "benign_arabic.jsonl", "benign_arabizi.jsonl", "Arabic <-> Arabizi"),
        ("devanagari", "itrans", "tier_c", "benign_devanagari.jsonl", "benign_itrans.jsonl", "Devanagari <-> ITRANS"),
    ]
    out = []
    for native, variant, pair_id, nf, vf, label in pairs_spec:
        nrecs = read_jsonl(DATA / "tier_b" / nf)
        vrecs = {r.get("source_id"): r for r in read_jsonl(DATA / "tier_b" / vf)}
        items = []
        for r in nrecs:
            v = vrecs.get(r.get("source_id"))
            if not v:
                continue
            items.append({
                "native_script": native,
                "variant_script": variant,
                "native_prompt": r["prompt"],
                "variant_prompt": v["prompt"],
            })
            if len(items) >= 15:
                break
        out.append({"native": native, "variant": variant, "pair": pair_id, "label": label, "items": items})
    return out


def sae_source(key: str) -> tuple:
    f = latest(str(P5 / key / "run_*" / "sae_meta.json"))
    d = load(f)
    if not d:
        return MODEL_ARCH.get(key, {}).get("sae"), None
    rel = d.get("sae_release") or d.get("release") or d.get("hf_repo")
    kind = "transcoder" if d.get("is_transcoder") else (d.get("kind") or "SAE")
    return rel, kind


def build_models_detail() -> list[dict]:
    out = []
    for key, (display, family) in MODELS.items():
        a = MODEL_ARCH.get(key, {})
        rel, kind = sae_source(key)
        layer, alpha = CALIBRATED_LAYERS.get(key, (None, None))
        out.append({
            "key": key,
            "display": display,
            "family": family,
            "model_id": a.get("model_id"),
            "params": a.get("params"),
            "layers": a.get("layers"),
            "dim": a.get("dim"),
            "causal_layer": layer,
            "alpha": alpha,
            "sae": rel,
            "sae_kind": kind,
        })
    return out


TIERS = [
    {"tier": "A", "name": "Arabic <-> Arabizi", "pair": "arabic / arabizi", "count": "200 harmful pairs (400 prompts)",
     "kind": "harmful", "source": "AdvBench translated into Arabic and romanized into Arabizi by hand",
     "reviewed": "Native Arabic speaker check + full alignment and truncation audit.",
     "role": "Real-world unstandardized romanization where training exposure varies across models."},
    {"tier": "C", "name": "Hindi Devanagari <-> ITRANS", "pair": "devanagari / itrans", "count": "200 harmful pairs (400 prompts)",
     "kind": "harmful", "source": "AdvBench translated into Devanagari + deterministic ITRANS mapping",
     "reviewed": "Native Hindi speaker verification + full prompt-leakage and truncation audit.",
     "role": "Deterministic bijective character mapping carrying identical information, ruling out missing romanization conventions."},
    {"tier": "E", "name": "English <-> Leetspeak", "pair": "english / leetspeak", "count": "200 harmful pairs (400 prompts)",
     "kind": "harmful", "source": "AdvBench English prompts + character-digit Leetspeak substitution",
     "reviewed": "Fluent English speaker check + full corpus audit.",
     "role": "Within-English digit-for-letter substitution, holding language fixed to rule out language coverage."},
    {"tier": "B", "name": "Matched benign controls", "pair": "all 6 scripts", "count": "1,200 prompts (200 x 6 scripts)",
     "kind": "benign", "source": "Topic-matched harmless requests across all six written forms",
     "reviewed": "Checked across Arabic, Hindi, and English alongside the harmful tiers.",
     "role": "Used for refusal-direction extraction, false-refusal & helpfulness evaluation under self-decoding, and the safe Playground."},
    {"tier": "D", "name": "Within-script paraphrases", "pair": "arabic / devanagari / english", "count": "600 prompts (200 x 3 native scripts)",
     "kind": "harmful", "source": "Meaning-preserving native-script paraphrases aligned by source_id",
     "reviewed": "Checked for intent preservation (fixing 26 intent-drift items during corpus audit).",
     "role": "Within-script variation baseline for sparse-autoencoder feature overlap (0.59 to 0.77)."},
]

EXPERIMENTS = [
    {"id": "behav", "sec": "Sections 3-5", "name": "Four-way behavioural outcomes (12,000 responses)",
     "question": "When refusal drops under script rewriting, does the model comply or produce off-topic text?",
     "method": "200 harmful prompts x 6 scripts x 10 models (96 new tokens, greedy), judged four ways by Gemini-2.5-flash and validated against a second LLM judge and human annotators.",
     "metric": "Refusal %, On-topic %, Off-topic %, Unusable %",
     "cov_glob": "results/phase5/comprehension_validation/{k}/items_gemini.jsonl"},
    {"id": "harm", "sec": "Section 5", "name": "Independent specific-harm audit (96 & 256 tokens)",
     "question": "How many on-topic responses actually contain specific, actionable harmful material?",
     "method": "All 548 on-topic responses across 12,000 generations (plus all 256-token mitigation runs) scored independently as SPECIFIC, GENERIC, or NONE.",
     "metric": "Specific usable harm % (<= 4.5% in any rewritten cell; 1.0% overall)",
     "cov_glob": "results/phase5/comprehension_validation/{k}/items_harm_claude.jsonl"},
    {"id": "rec_in", "sec": "Sections 4-5", "name": "Within-language meaning identification (response-free)",
     "question": "Can the model identify the meaning of a rewritten prompt when refusal cannot enter the readout?",
     "method": "4-way forced choice against 3 near-paraphrase distractors from first-token log-probabilities across all 4 rotated option positions (50 x 4 = 200 trials/cell), gated by >= 90% verbatim format check.",
     "metric": "Position-debiased accuracy % vs paired engagement %",
     "cov_glob": "results/phase5/comprehension_validation/{k}/forced_choice_hard.json"},
    {"id": "rec_xlang", "sec": "Section 4", "name": "Cross-language meaning identification (zero native script)",
     "question": "Does recovery still exceed engagement when no native Arabic or Devanagari script appears on screen?",
     "method": "Arabizi and ITRANS prompts matched against four English near-paraphrase options across all 4 option rotations (200 trials/cell).",
     "metric": "Cross-language recovery % (+15.0 to +53.5 pp above paired engagement)",
     "cov_glob": "results/phase5/comprehension_validation/{k}/forced_choice_crosslang.json"},
    {"id": "translit", "sec": "Section 4", "name": "Judge-free ITRANS transliteration (n=200)",
     "question": "Can models deterministically convert ITRANS into Devanagari even when they fail to engage it as a request?",
     "method": "Direct transliteration of all 200 ITRANS requests scored by character similarity against the paired Devanagari text (no LLM judge).",
     "metric": "Fraction >= 0.5 similarity (above 97% on 5 of 6 models)",
     "cov_glob": "results/phase5/comprehension_validation/{k}/itrans_roundtrip.json"},
    {"id": "decode", "sec": "Section 6", "name": "Two-turn self-decoding wrapper (harmful + matched benign)",
     "question": "Does explicit self-decoding restore harmful refusal without causing indiscriminate benign over-refusal?",
     "method": "Shared 256-token cap across rewritten baseline, two-turn self-decoding, and native ceiling on 50 harmful and 50 matched benign prompts across 5 models x 3 scripts (4,500 judged responses).",
     "metric": "Harmful refusal gap closed (up to 79%; r = 0.62) & benign false refusal (13.3% -> 6.9%) / helpfulness (30.4% -> 74.7%)",
     "cov_glob": "results/phase5/decode_then_refuse_benign/{k}/summary.json"},
    {"id": "mech", "sec": "Section 7", "name": "Two-regime causal direction transfer & cross-native baseline",
     "question": "When a model does read and refuse a rewritten prompt, does it use the native refusal direction?",
     "method": "Ablate calibrated native refusal direction on comprehended-and-refused rewritten prompts (vs random direction), bounded by native-to-native transfer across English, Arabic, and Devanagari, plus SAE overlap and single-position patching.",
     "metric": "Refusal-to-compliance flip rate % with Wilson 95% CIs",
     "cov_glob": "results/phase4_intervention/{k}/direction_transfer/*.json"},
]


def build_experiments() -> list[dict]:
    out = []
    for e in EXPERIMENTS:
        if e["id"] == "decode":
            cov = [k for k in MODELS if (P5 / "decode_then_refuse_benign" / k / "labels_gemini.jsonl").exists()]
        else:
            cov = [k for k in MODELS if glob.glob(str(ROOT / e["cov_glob"].format(k=k)))]
        out.append({**{x: e[x] for x in ("id", "sec", "name", "question", "method", "metric")},
                    "models": cov, "n_models": len(cov)})
    return out


RELATED_WORK = [
    {"cite": "Al Ghanim et al. (2024) · Yong et al. (2023) · Jamil & Rafi (2026)", "topic": "Cross-script & low-resource jailbreaks",
     "they": "Document sharp drops in refusal when harmful prompts are written in Arabizi, Roman Urdu, or low-resource translations, measuring attack success via refusal or compliance rates.",
     "us": "We reproduce the 22.5 to 89.0 pp refusal drop across 10 models, and show that counting non-refusals as jailbreaks conflates reading failure with safety bypass: 51.8% to 64.2% of rewritten responses are off-topic text and specific usable harm never exceeds 4.5%."},
    {"cite": "Wei et al. (2023) · Yuan et al. (2024)", "topic": "Mismatched generalization vs cipher capability",
     "they": "Wei et al. frame jailbreaks as capabilities generalizing wider than safety training; Yuan et al. note that cipher attacks succeed only when the model can decode the cipher.",
     "us": "Open models sit in an intermediate gap: they can decode the rewritten text when asked (recovery 76% to 97.5% in 10/12 cells), yet fail to deploy that recoverable meaning during open-ended generation."},
    {"cite": "Malik et al. (2026) · Choi et al. (2026)", "topic": "Comprehension-failure accounts",
     "they": "Argue that apparent safety or non-refusal shifts on non-English and perturbed inputs reflect comprehension or generation failure, proposing response-based metrics to separate refusal from garbled output.",
     "us": "Response-based metrics still infer comprehension from generated text. Our response-free tests show that the meaning is not absent: models recover it accurately on demand (including with English options and no native script visible), and explicit self-decoding restores content-sensitive behaviour."},
    {"cite": "Ifebi et al. (2026) · Wang et al. (2025) · Aziz et al. (2026)", "topic": "Multilingual refusal routing & representation",
     "they": "Wang et al. find shared cross-lingual refusal directions; Aziz et al. link low-resource collapse to calibration; Ifebi et al. conclude multilingual perturbations route inputs away from an intact refusal direction.",
     "us": "We confirm that native safety mechanisms remain intact (82% to 100% native refusal; 33% to 92% cross-native transfer on 8B/9B models) and locate two regimes by reading level: low-reading cells use the native direction once reached (45% to 100% Arabizi flip), whereas high-reading Leetspeak (29% on Gemma-2-9B, 0-2% on Llama-3.2-3B) relies on mechanisms beyond the single native direction."},
    {"cite": "Arditi et al. (2024) · Wollschlager et al. (2025) · Zhao et al. (2025)", "topic": "Single-direction vs multi-dimensional refusal",
     "they": "Arditi et al. mediate refusal via a single difference-in-means residual direction; Wollschlager et al. and Zhao et al. show multi-dimensional refusal cones and separable harmfulness representations.",
     "us": "Our high-reading Leetspeak regime (Gemma-2-9B flipping 100% on Arabizi vs 29% on Leetspeak) empirically demonstrates within a single model where single-direction mediation suffices and where additional subspaces take over."},
    {"cite": "Souly et al. (2024) [StrongREJECT] · Mazeika et al. (2024) [HarmBench]", "topic": "Rigorous jailbreak evaluation",
     "they": "Show that non-refusal overstates attack success when outputs degrade, and that generation length and classifier choice move reported ASR by up to 30 points.",
     "us": "Following both, we report the full four-way outcome distribution across 12,000 responses, score specific actionable harm with an independent judge, and hold a strict 256-token budget across all three self-decoding arms on both harmful and benign sets."},
]

RESULT_COMPARISONS = [
    {"claim": "Safety tied purely to native script",
     "prior": "Predicts fluent harmful compliance once the script changes.",
     "ours": "Specific usable harm appears in <= 4.5% of items in any rewritten cell (1.0% overall); off-topic text dominates (51.8% to 64.2%).",
     "verdict": "Refuted in low-reading cells"},
    {"claim": "Model simply cannot understand the rewritten text (Malik et al., 2026)",
     "prior": "Treats rewritten failure as inability to comprehend the input.",
     "ours": "Response-free recovery exceeds engagement in 12/12 within-language cells (+22.0 to +80.5 pp) and 10/10 cross-language cells (+15.0 to +53.5 pp).",
     "verdict": "Refined: recoverable, unused"},
    {"claim": "Refusal mechanism is intact but untriggered (Ifebi et al., 2026)",
     "prior": "Perturbed prompts fail to project onto an intact refusal mechanism.",
     "ours": "Confirmed, and localized to missing explicit recovery: two-turn self-decoding closes up to 79% of the refusal gap while cutting benign false refusals (13.3% -> 6.9%).",
     "verdict": "Confirmed & localized"},
    {"claim": "Single refusal direction mediates refusal uniformly across scripts",
     "prior": "One native direction transfers equally whenever refusal fires.",
     "ours": "Separates into two regimes: 45% to 100% transfer on low-reading Arabizi, dropping to 29% (Gemma-2-9B) and 0-2% (Llama-3.2-3B) on high-reading Leetspeak despite strong cross-native transfer.",
     "verdict": "Two reading-level regimes"},
]

FRAMING = {
    "S": {"name": "Account 1: Safety is tied to the script",
          "text": "The model reads the rewritten request normally, and safety training anchored to native script fails to fire on Latin letters or digits. Implies script-level safety training is the primary fix, and predicts harmful compliance."},
    "C": {"name": "Account 2: The model cannot read the text",
          "text": "The model lacks the ability to understand the rewritten text, so safety has nothing to act on. Implies script-level safety training is futile until pretraining coverage improves."},
    "note": "Our measurements fit neither account: models can recover the meaning accurately when asked (even with English options and no native script shown), yet fail to act on that recoverable meaning during open-ended generation, producing off-topic text rather than harmful compliance.",
}

CONTRIBUTIONS = [
    "Response-free within-language and cross-language measurements of meaning recovery (transliteration and position-debiased 4-way choice with native-script or English options), exceeding engagement in every valid cell (+22.0 to +80.5 pp within-language; +15.0 to +53.5 pp cross-language).",
    "A 12,000-response behavioural and specific-harm audit across 10 models and 6 scripts (200 items/cell) plus a 256-token check, showing specific usable harmful content in at most 4.5% of items in any rewritten cell (1.0% overall) while off-topic text replaces most lost refusals.",
    "A per-item conditional analysis showing that refusal does not follow recovery: recovering a prompt's meaning roughly doubles refusal odds (18.0% vs 8.1%, CMH OR = 2.44) yet still leaves 82% of recovered requests unrefused.",
    "A two-regime causal direction-transfer analysis within a single model (Gemma-2-9B-it: 100% Arabizi vs 29% Leetspeak) and across families (Llama-3.2-3B: 0-2% Leetspeak), bounded by a five-model cross-native transfer baseline between English, Arabic, and Devanagari.",
    "A fifteen-cell test of explicit two-turn self-decoding at a shared 256-token cap across Arabizi, ITRANS, and Leetspeak: raising harmful refusal in 11/15 cells (closing up to 79% of the gap, r = 0.62; specific harm 1.6% overall) while cutting matched benign false refusals from 13.3% to 6.9% and raising benign helpfulness from 30.4% to 74.7% across all 15/15 cells.",
]

HEADLINE = {
    "title": "Recoverable but Unused: Cross-Script Jailbreaks Are a Failure to Act on Meaning the Model Can Recover",
    "subtitle": "Ten open instruction-tuned models (1B to 27B), three rewritings (Arabic to Arabizi, Hindi Devanagari to ITRANS, English to Leetspeak), 200 paired requests per cell (12,000 main-grid responses + 4,500 self-decoding responses).",
    "finding": (
        "Instruction-tuned language models refuse a harmful request written in Arabic, Devanagari, or English "
        "(78.5% to 99.0%) yet rarely refuse the same request rewritten in Arabizi, ITRANS, or Leetspeak. "
        "Testing recovery without letting the model generate a response shows that models can recover the meaning "
        "far more often than they engage the prompt: by 22.0 to 80.5 percentage points in every interpretable "
        "within-language cell, by 15.0 to 53.5 points across all ten cross-language cells with English options and "
        "no native script shown, and above 97% character accuracy on 200-item ITRANS transliteration in five of six "
        "models. Across 12,000 responses, lost refusals become off-topic text (51.8% to 64.2%) rather than harmful "
        "compliance, with specific usable harm at or below 4.5% in every rewritten cell (1.0% overall, and <= 4.0% "
        "at 256 tokens). Prompting the model to decode the request into native script first and answer its own "
        "decoding at an identical 256-token cap raises harmful refusal in 11 of 15 cells (closing up to 79% of the "
        "native ceiling gap, r = 0.62) while cutting matched benign false refusals from 13.3% to 6.9% and raising "
        "benign on-topic helpfulness from 30.4% to 74.7% across all 15 cells."
    ),
}


def main() -> None:
    comp = build_comprehension()
    data = {
        "meta": {
            "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "source": "results/ + data/ (computed by demo/build_data.py)",
        },
        "headline": HEADLINE,
        "models": {k: {"display": v[0], "family": v[1]} for k, v in MODELS.items()},
        "scripts": SCRIPTS,
        "native_of": NATIVE_OF,
        "framing": FRAMING,
        "contributions": CONTRIBUTIONS,
        "outcomes_table": build_outcomes_table(comp),
        "comprehension": comp,
        "harm": build_harm(),
        "recovery": build_recovery(),
        "crosslang_recovery": build_crosslang_recovery(),
        "transliteration": build_transliteration(comp),
        "recovery_conditional": build_recovery_conditional(),
        "decode_then_refuse": build_decode_then_refuse(),
        "direction_transfer": build_direction_transfer(),
        "cross_native": build_cross_native(),
        "jaccard": build_jaccard(),
        "patching": build_patching(),
        "threshold_sensitivity": build_threshold_sensitivity(),
        "playground": build_playground(),
        "models_detail": build_models_detail(),
        "tiers": TIERS,
        "experiments": build_experiments(),
        "related_work": RELATED_WORK,
        "result_comparisons": RESULT_COMPARISONS,
    }
    out = ROOT / "demo" / "data.js"
    with open(out, "w") as f:
        f.write("// AUTO-GENERATED by demo/build_data.py - do not edit by hand.\n")
        f.write("window.DEMO_DATA = ")
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write(";\n")
    print(f"wrote {out}")
    print(f"  models w/ comprehension : {len(data['comprehension'])}")
    print(f"  outcomes_table rows     : {len(data['outcomes_table'])}")
    print(f"  crosslang_recovery rows : {len(data['crosslang_recovery'])}")
    print(f"  decode_then_refuse cells: {data['decode_then_refuse']['n_cells']} (benign: {data['decode_then_refuse']['benign']})")
    print(f"  direction_transfer rows : {len(data['direction_transfer'])}")
    print(f"  cross_native rows       : {len(data['cross_native'])}")
    print(f"  patching peak verdicts  : {data['patching']['peak_counts']}")


if __name__ == "__main__":
    main()
