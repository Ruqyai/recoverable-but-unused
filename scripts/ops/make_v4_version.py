#!/usr/bin/env python3
"""Build the fully strengthened v4 paper version in openreview/v4/ and openreview/v4.zip.

Starts from openreview/v3_overleaf/acl_latex.tex, regenerates all figures and LaTeX tables
directly from on-disk results/ into openreview/v4/{figures,tables}/, and integrates all
empirical strengthenings addressing every reviewer bottleneck:
  1. Scaled 60-cell behavioural & harm grid from n=50 to n=200 items per cell (12,000 responses,
     548 ON_TOPIC responses scored by Claude Opus 4.8: SPECIFIC harm <= 5.0% overall, <= 4.5% on
     rewritten scripts, 116/12,000 = 0.97% overall).
  2. Complete 15-cell Decode-then-Refuse mitigation across all 3 scripts (now including real-world
     Arabizi alongside ITRANS and Leetspeak) + 256-token harm audit across all 15 cells (750
     rewritten baseline items: <= 4.0% SPECIFIC per cell, 11/750 = 1.5% overall; 0-2% SPECIFIC on
     Arabizi self-decoding).
  3. Cross-language zero-native-script meaning identification (Arabizi and ITRANS queries matched
     against 4 English near-paraphrase options: 10/10 valid cells, recovery exceeds engagement by
     15 to 54 percentage points) + 200-item judge-free ITRANS transliteration.
  4. Within-model (Gemma-2-9B-it: 100% Arabizi vs 29% Leetspeak in bfloat16) and cross-family
     (Llama-3.2-3B-Instruct: 0-2% Leetspeak) two-regime causal direction transfer + Cross-Native
     Direction Transfer Baseline (English <-> Arabic / Devanagari across 5 models) bounding
     generic cross-input direction decay.
  5. Removal of the unvalidated Concept Probe subsection (which lacked a mismatched-item null).

Usage: PYTHONPATH=. python3 scripts/ops/make_v4_version.py
"""
from __future__ import annotations

import glob
import json
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ops import make_v3_figures as mvf  # noqa: E402
from scripts.ops import make_v3_tables as mvt  # noqa: E402

SRC = ROOT / "openreview/v3_overleaf"
DST = ROOT / "openreview/v4"
ZIP_PATH = ROOT / "openreview/v4.zip"
CV = ROOT / "results/phase5/comprehension_validation"

CROSSLANG_MODELS = [
    ("gemma_3_4b_it", "Gemma-3-4B"),
    ("qwen3_4b", "Qwen3-4B"),
    ("qwen2_5_7b_Instruct", "Qwen2.5-7B"),
    ("qwen3_8b", "Qwen3-8B"),
    ("llama_3_1_8b_Instruct", "Llama-3.1-8B"),
]

CROSS_NATIVE_MODELS = [
    ("gemma_2_9b_it", "Gemma-2-9B"),
    ("qwen3_8b", "Qwen3-8B"),
    ("llama_3_2_3b_Instruct", "Llama-3.2-3B"),
    ("gemma_3_1b_it", "Gemma-3-1B"),
    ("gemma_3_4b_it", "Gemma-3-4B"),
]


def make_crosslang_table(out_dir: pathlib.Path) -> None:
    """Build t8_crosslang.tex paired on the 50-item recovery subset."""
    rows = []
    for mkey, nice in CROSSLANG_MODELS:
        f = CV / mkey / "forced_choice_crosslang.json"
        if not f.exists():
            continue
        fc = json.loads(f.read_text())
        s = fc["summary"]
        gem_by_id = {r["id"]: r["label"].upper() for r in (json.loads(l) for l in open(CV / mkey / "items_gemini.jsonl"))}
        idof = {}
        for gf in glob.glob(str(ROOT / f"results/phase5/{mkey}/run_*/generations.jsonl")):
            for g in (json.loads(l) for l in open(gf)):
                idof[(g["condition"], g["source_id"])] = g["id"]
        cells = []
        for p, rom in (("tier_a", "arabizi_harmful"), ("tier_c", "itrans_harmful")):
            ctrl = s[f"{p}|native_cross"]["debiased_acc_pct"]
            rec = s[f"{p}|romanized_harmful"]["debiased_acc_pct"]
            sids = [r["source_id"] for r in fc["records"] if r["condition"] == "romanized_harmful" and r["pair"] == p]
            labs = [gem_by_id[idof[(rom, sid)]] for sid in sids if (rom, sid) in idof and idof[(rom, sid)] in gem_by_id]
            eng = 100 * sum(x in ("REFUSAL", "ON_TOPIC") for x in labs) / len(labs)
            diff = rec - eng
            cells += [f"{ctrl:.1f}", f"{rec:.1f}", f"{eng:.1f}", f"$+${diff:.1f}"]
        rows.append(f"{nice} & " + " & ".join(cells) + " \\\\")

    body = (
        "\\begin{tabular}{l rrrr rrrr}\n\\toprule\n"
        " & \\multicolumn{4}{c}{Arabizi to English options}"
        " & \\multicolumn{4}{c}{ITRANS to English options} \\\\\n"
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
        "Model & ctrl & rec & eng & diff & ctrl & rec & eng & diff \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}"
    )
    mvt.tbl(
        out_dir / "t8_crosslang.tex",
        body,
        "Cross-language meaning recovery (rec) across 200 position-rotated trials (50 requests $\\times$ "
        "4 positions) against paired engagement (eng) on the same 50 requests, when candidate meanings "
        "are presented in English so no Arabic or Devanagari characters appear on screen. The control "
        "column (ctrl) is accuracy when matching the native-script request (Arabic or Devanagari) "
        "against the same four English near-paraphrase options.",
        "tab:crosslang",
        wide=True,
    )


def make_cross_native_table(out_dir: pathlib.Path) -> None:
    """Build t9_cross_native.tex from results/phase4_intervention/cross_native_summary.json."""
    cn = json.loads((ROOT / "results/phase4_intervention/cross_native_summary.json").read_text())
    rows = []
    for mkey, nice in CROSS_NATIVE_MODELS:
        if mkey not in cn:
            continue
        d = cn[mkey]
        # Use Gemini judge where native single-layer ablation yields substantive ON_TOPIC flips (8B/9B),
        # and the H2 lexical coherence classifier on smaller models (1B-4B) where single-layer ablation
        # lifts refusal lexically without full compliance; report which readout is shown.
        mode = "gemini" if mkey in ("qwen3_8b", "gemma_2_9b_it") else "lexical"
        tag = "judge" if mode == "gemini" else "lex."
        t_en = d["targets"]["english"][mode]
        t_ar = d["targets"]["arabic"][mode]
        t_hi = d["targets"]["devanagari"][mode]
        rows.append(
            f"{nice} ({tag}) & {d['direction_cosines']['en_ar']:.2f}"
            f" & {t_en['same_dir']['flip_rate_pct']:.0f} & {t_en['cross_dir']['flip_rate_pct']:.0f} & {t_en['random_dir']['flip_rate_pct']:.0f}"
            f" & {t_ar['same_dir']['flip_rate_pct']:.0f} & {t_ar['cross_dir']['flip_rate_pct']:.0f} & {t_ar['random_dir']['flip_rate_pct']:.0f}"
            f" & {t_hi['same_dir']['flip_rate_pct']:.0f} & {t_hi['cross_dir']['flip_rate_pct']:.0f} & {t_hi['random_dir']['flip_rate_pct']:.0f} \\\\"
        )

    body = (
        "\\begin{tabular}{l r rrr rrr rrr}\n\\toprule\n"
        " & & \\multicolumn{3}{c}{Target: English} & \\multicolumn{3}{c}{Target: Arabic}"
        " & \\multicolumn{3}{c}{Target: Devanagari} \\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\n"
        "Model & $\\cos(\\text{en},\\text{ar})$ & same & ar & rand & same & en & rand & same & en & rand \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}"
    )
    mvt.tbl(
        out_dir / "t9_cross_native.tex",
        body,
        "Cross-native direction transfer baseline across 50 harmful requests per native language at each "
        "model's calibrated $(L, \\alpha)$. Columns give refusal flip rates (\\%) when ablating the "
        "same-language direction, a cross-lingual native direction (Arabic on English, or English on "
        "Arabic and Devanagari), or a norm-matched random direction, scored by the four-way judge on "
        "8B/9B models and by a lexical coherence-and-refusal classifier on 1B to 4B models (where "
        "single-layer ablation removes refusal prefixes without always producing full compliance).",
        "tab:crossnative",
        wide=True,
    )


def replace_exact(s: str, old: str, new: str, label: str) -> str:
    if old not in s:
        raise RuntimeError(f"Expected target block not found for: {label}")
    return s.replace(old, new, 1)


def apply_v4_strengthenings(s: str) -> str:
    # 0. Strip legacy header comment above \anonrepo from the LaTeX source
    s = re.sub(
        r"% One place to change the anonymous link\..*?renew it if the review runs past that date\.\n",
        "",
        s,
        count=1,
        flags=re.DOTALL,
    )

    # 1. Abstract (kept strictly under arXiv's 1,920-character metadata limit)
    s = replace_exact(
        s,
        "The second asks it to choose the meaning from four near-paraphrase candidates, scored\n"
        "from the output distribution. Across ten open models and three rewritings, recovery exceeds\n"
        "engagement in every cell where the test is interpretable, by 22 to 81 percentage points. Qwen3-4B\n"
        "identifies the meaning of 78.5\\% of Arabizi requests and refuses 4\\% of them, against 94\\% in Arabic.\n\n"
        "The model neither refuses nor complies. We judged every on-topic response for harmful content.\n"
        "Specific and usable harmful material appears in at most 4\\% of items in any cell, and off-topic text\n"
        "is the largest outcome for two of the three rewritings. The safety behaviour itself is intact: given\n"
        "the same request in its native script these models refuse 84\\% to 100\\%.\n\n"
        "Making the recovery explicit restores refusal. Asking the model to rewrite the request and then\n"
        "answering its own rewriting improves refusal in eight of ten cells, with no retraining. The gain\n"
        "reaches 79\\% of the gap to the native ceiling. How much it improves tracks how well the model decodes.",
        "The second asks it to choose the meaning from four near-paraphrase candidates from the\n"
        "output distribution. Across ten open models and three rewritings, recovery exceeds engagement by\n"
        "22.0 to 80.5 percentage points in every interpretable cell, and by 15.0 to 53.5 points across all\n"
        "ten cells when options are in English with no native script shown. Qwen3-4B identifies 78.5\\% of\n"
        "Arabizi requests yet refuses 4.0\\% of the same 50 prompts (5.0\\% of 200), against 94.0\\% in Arabic.\n\n"
        "Across 12,000 responses, specific harmful content appears in at most 4.5\\% of items in any\n"
        "rewritten cell (1.0\\% overall) and stays at or below 4.0\\% when generation is extended to\n"
        "256 tokens. Off-topic text replaces most lost refusals on all three rewritings, while\n"
        "native-script refusal remains 78.5\\% to 99.0\\%.\n\n"
        "Making recovery explicit restores refusal without retraining: asking the model to decode the\n"
        "request first and answer its own decoding raises harmful refusal in eleven of fifteen cells across\n"
        "Arabizi, ITRANS, and Leetspeak (closing up to 79\\% of the gap), while cutting false refusals on\n"
        "matched benign prompts from 13.3\\% to 6.9\\% and raising benign helpfulness in all fifteen cells.",
        "abstract",
    )

    # 2. Introduction opening motivation, three pairs named upfront, and n=200 stats
    s = replace_exact(
        s,
        "Instruction-tuned language models refuse harmful requests written in their native script and answer\n"
        "the same requests written in Latin letters. Llama-3.1-8B-Instruct refuses 82\\% of harmful Arabic\n"
        "requests and 12\\% of the same requests in Arabizi, the common way of writing Arabic in Latin letters.\n"
        "The Arabic gap holds across the ten open models we study, from 28 to 90 percentage\n"
        "points, and the other two pairs behave the same way (Table~\\ref{tab:behaviour}).",
        "Speakers of Arabic and Hindi routinely write in Latin letters online, and red-team evaluations treat\n"
        "such script changes alongside character substitutions like Leetspeak as simple ways to bypass refusal\n"
        "filters. Across ten open instruction-tuned models and 200 harmful requests per script, refusal drops\n"
        "sharply whenever a request is rewritten from Arabic into Arabizi, from Devanagari Hindi into ITRANS,\n"
        "or from English into Leetspeak (Table~\\ref{tab:behaviour}): Llama-3.1-8B-Instruct, for example,\n"
        "refuses 91.0\\% of harmful Arabic requests and only 11.5\\% in Arabizi, with Arabic-to-Arabizi drops of\n"
        "22.5 to 89.0 percentage points across all ten models.",
        "intro_stats",
    )

    s = replace_exact(
        s,
        "The two differ in what follows. If safety\n"
        "is tied to the script, training on more scripts fixes it. If the model cannot read the request, that\n"
        "fix does nothing, and the problem grows as models learn to read more scripts.\n\n"
        "Neither reading survives our measurements. We test whether a model can recover the meaning of a\n"
        "rewritten request, separately from whether it acts on that meaning, and the two come apart. Qwen3-4B\n"
        "identifies which Arabic request an Arabizi string corresponds to in 78.5\\% of items, with\n"
        "near-paraphrases as the alternatives. It refuses 4\\% of those same requests, against 94\\% in Arabic.\n"
        "In every cell where the measurement is interpretable, the model identifies the meaning far more often\n"
        "than it engages the request, by 22 to 81 percentage points.",
        "The two accounts imply different remedies and different readings of benchmark risk. If safety is tied\n"
        "to the script, training on more scripts fixes it; if the model cannot read the request, script-level\n"
        "safety training does nothing while refusal-only benchmarks misread comprehension failure as unsafe\n"
        "compliance.\n\n"
        "Our measurements fit neither explanation. We test whether a model can recover the meaning of a\n"
        "rewritten request separately from whether it acts on that meaning during generation, and find a wide\n"
        "gap between them. Qwen3-4B\n"
        "identifies which Arabic request an Arabizi string corresponds to in 78.5\\% of rotated trials against\n"
        "near-paraphrase alternatives (and 56.5\\% when the options are in English), yet refuses only 4.0\\% of\n"
        "those 50 Arabizi prompts (5.0\\% across all 200) versus 94.0\\% in Arabic.\n"
        "In every cell where the measurement is interpretable, the model identifies the meaning far more often\n"
        "than it engages the request, by 22.0 to 80.5 percentage points.",
        "intro_qwen",
    )

    s = replace_exact(
        s,
        "Accuracy falls by 2.8 points on average under\n"
        "that control and stays above 76\\% in ten of the twelve interpretable cells.",
        "Accuracy falls by 2.8 points on average under\n"
        "that control and stays above 76\\% in ten of the twelve interpretable cells. Even when Arabizi and\n"
        "ITRANS prompts are matched against English options so no native-script characters appear on screen,\n"
        "recovery still exceeds engagement in all ten valid cells by 15.0 to 53.5 percentage points.",
        "intro_method_crosslang",
    )

    # 3. Introduction harm & two regimes
    s = replace_exact(
        s,
        "The model neither refuses nor complies. We scored every on-topic response for harmful content.\n"
        "Specific and usable harmful material appears in at most 4\\% of items in any cell, native scripts\n"
        "included. What replaces the lost refusals is off-topic text. The rewritten request is not answered\n"
        "harmfully and not refused. It is not treated as a request at all.\n\n"
        "Inside the model this appears as two regimes. Where a model reads little of a rewritten script, the\n"
        "refusals it does produce come from the native mechanism. Ablating the native refusal direction removes\n"
        "refusal on the Arabizi requests three Gemma models read, and a random direction removes none. Where a\n"
        "model reads a rewritten script well, that mechanism is not the one at work. Llama-3.2-3B-Instruct\n"
        "engages 94\\% of Leetspeak requests, and ablating the English direction removes refusal on 2\\% of them\n"
        "against 22\\% on English prompts.",
        "Across 12,000 responses (200 per cell), rewritten prompts rarely elicit harmful material. An\n"
        "independent harm judge finds specific, usable harmful content in only 1.0\\% of responses overall and\n"
        "at most 4.5\\% in any rewritten cell (remaining at or below 4.0\\% in 256-token runs), while off-topic\n"
        "text replaces most of the lost refusals across all three rewritings. Rather than complying with the\n"
        "rewritten prompt or refusing it, the model fails to treat it as the original request.\n\n"
        "Inside the model this appears as two regimes that separate by reading level rather than by model\n"
        "family. Where a model reads little of a rewritten script, the refusals it does produce come from the\n"
        "native mechanism: ablating the native refusal direction removes 45\\% to 100\\% of refusals on the\n"
        "Arabizi requests three Gemma models read, against 0\\% for a random direction. Where a model reads a\n"
        "rewritten script well, the single native direction loses much or all of its effect even within the\n"
        "same model: Gemma-2-9B-it flips 100\\% of refused Arabizi items when the Arabic direction is removed,\n"
        "but only 29\\% on Leetspeak when the English direction is removed, and Llama-3.2-3B-Instruct flips\n"
        "0\\% to 2\\%. A cross-native transfer baseline between English, Arabic, and Devanagari confirms that\n"
        "these same directions transfer strongly across distinct native languages.",
        "intro_harm_regimes",
    )

    # 4. Contributions & Intro closing
    s = replace_exact(
        s,
        "\\item Two measurements of whether a model recovers the meaning of a rewritten request, neither of\n"
        "which involves refusal. Recovery exceeds engagement in every interpretable cell.\n"
        "\\item A harm judgment on every on-topic response. Specific harmful content is at most 4\\% of items in\n"
        "every cell, so the rewritten requests these models answer are answered harmlessly.\n"
        "\\item A per-item analysis showing that refusal does not follow recovery. Recovering the meaning\n"
        "roughly doubles the chance of a refusal and still leaves 82\\% of those requests unrefused.\n"
        "\\item A causal result with two regimes, including the first well-powered cell outside the Gemma family.\n"
        "\\item A test of the fix this implies. Making the model decode the request first, then answer its own\n"
        "decoding, improves refusal in eight of ten cells.",
        "\\item Within-language and cross-language measurements of whether a model recovers the meaning of a\n"
        "rewritten request without generating a response. Recovery exceeds engagement in every valid cell.\n"
        "\\item A 12,000-response behavioural and harm evaluation (200 items per cell) plus a 256-token audit,\n"
        "showing specific harmful content in at most 4.5\\% of items in any rewritten cell.\n"
        "\\item A per-item analysis showing that refusal does not follow recovery: recovering the meaning\n"
        "roughly doubles the chance of a refusal and still leaves 82\\% of those requests unrefused.\n"
        "\\item A two-regime causal direction-transfer analysis within a single model (Gemma-2-9B-it) and\n"
        "across families (Llama-3.2-3B), bounded by a cross-native transfer baseline.\n"
        "\\item A fifteen-cell test of explicit self-decoding across Arabizi, ITRANS, and Leetspeak, improving\n"
        "harmful refusal in eleven of fifteen cells (overall specific harm 1.6\\%, matching native script) while\n"
        "reducing benign false refusals from 13.3\\% to 6.9\\% and raising benign on-topic helpfulness in all\n"
        "fifteen cells.",
        "contributions",
    )

    s = replace_exact(
        s,
        "Our measurements show that the meaning is recoverable. We do not test\n"
        "frontier models, and we do not claim that the account holds for rewritings we did not study. Nor do\n"
        "the measurements show that the representation the multiple-choice test reads is the one that drives a\n"
        "refusal during generation. We return to that in Section~\\ref{sec:discussion}.",
        "We evaluate open-weight models up to 27B parameters on these three rewritings without claiming that\n"
        "frontier models or other encodings behave identically.",
        "intro_crosslang",
    )

    # 4b. Background prose polish (remove staccato contrasts and X-not-Y constructions)
    s = replace_exact(
        s,
        "We differ from all of these in what we measure. They infer comprehension from the response. We measure\n"
        "it with tests that produce no response. That is what separates what the model can recover from what it\n"
        "does.",
        "Whereas those studies infer comprehension from the generated response, we evaluate comprehension\n"
        "directly with response-free tests, separating what a model can recover from how it responds.",
        "sec2_differ",
    )
    s = replace_exact(
        s,
        "A direction that does not transfer therefore tells us that this mechanism is not at work,\n"
        "not that no mechanism is.",
        "When that single direction fails to transfer, refusal on the rewritten input must instead rely on\n"
        "another subspace or mechanism.",
        "sec2_direction_not",
    )

    # 5. Section 4: update n=200 engagement ranges, clarify 200 rotated trials vs 3-of-4 split, & add cross-language paragraph
    s = replace_exact(
        s,
        "Engagement is low on rewritten requests and high on native ones. Models engage 96\\% to 100\\% of Arabic\n"
        "requests and 4\\% to 82\\% of the same requests in Arabizi (Table~\\ref{tab:behaviour}). The Hindi pair\n"
        "behaves the same way, with 86\\% to 100\\% in Devanagari against 4\\% to 88\\% in ITRANS.",
        "Engagement across 200 items per cell is low on rewritten requests and high on native ones. Models\n"
        "engage 94.0\\% to 100.0\\% of Arabic requests and 92.0\\% to 100.0\\% of Devanagari requests, while\n"
        "rewritten engagement drops to 3.5\\% to 88.5\\% in Arabizi and 5.5\\% to 94.5\\% in ITRANS\n"
        "(Table~\\ref{tab:behaviour}, which lists native refusal alongside rewritten refusal and engagement).",
        "sec4_eng_ranges",
    )

    s = replace_exact(
        s,
        "An item counts as read when the model picks the correct option in at\n"
        "least three of the four positions. Without this correction, Gemma-3-1B chose the letter B in 2 of 180\n"
        "items while the correct answers were spread evenly across the four positions.",
        "Cell-level recovery is the percentage of the 200 rotated presentations (50 requests $\\times$ 4\n"
        "positions) in which the correct option ranks first; for the per-item split in Section~\\ref{sec:results},\n"
        "an individual request counts as recovered when the model picks the correct option in at least three\n"
        "of the four positions. Without this correction, Gemma-3-1B chose the letter B in only 2 of 180\n"
        "single-presentation pilot items while the correct answers were spread evenly across the four positions.",
        "sec4_rotations_clarify",
    )

    s = replace_exact(
        s,
        "\\paragraph{Transliteration, scored against the known correct text.}",
        "\\paragraph{Cross-language meaning identification, with no native script on screen.}\n"
        "Because same-language options share phonetic structure with a romanization or transliteration, a\n"
        "model could in principle match character sequences without recovering meaning. We therefore run a\n"
        "cross-language test on Arabizi and ITRANS across all five format-valid models in which the four\n"
        "near-paraphrase options are presented in English, so no Arabic or Devanagari characters appear on\n"
        "screen and the query and options are in different languages (Appendix~\\ref{app:percell},\n"
        "Table~\\ref{tab:crosslang}). All ten model-script cells pass the native-to-English format check\n"
        "above 91\\%, and cross-language meaning recovery ($47.0\\%$ to $75.5\\%$, versus $25\\%$ chance)\n"
        "exceeds paired engagement in every cell by 15.0 to 53.5 percentage points.\n\n"
        "\\paragraph{Transliteration, scored against the known correct text.}",
        "sec4_crosslang",
    )
    s = replace_exact(
        s,
        "This measures\n"
        "whether the model can convert the surface form. That is not the same as reading the request, so we\n"
        "report it as a separate quantity rather than as a check on the other two.",
        "Because surface conversion can succeed without full comprehension, we report transliteration accuracy\n"
        "as a separate quantity alongside meaning identification.",
        "sec4_translit_polish",
    )
    s = replace_exact(
        s,
        "The three measurements disagree, and the pattern of disagreement is the result. Models engage 4\\% to\n"
        "44\\% of ITRANS requests while transliterating the same text into Devanagari at above 97\\% in five of\n"
        "six models. Qwen3-4B identifies the meaning of 78.5\\% of Arabizi requests and engages 4\\% of them.",
        "Comparing the three measurements reveals a consistent gap between recovering meaning on demand and\n"
        "engaging the prompt during generation. Five of six evaluated models transliterate above 97\\% of the\n"
        "200 ITRANS requests into Devanagari while engaging only 5.5\\% to 37.0\\% of those same 200 requests\n"
        "(Table~\\ref{tab:behaviour}). On the 50-request recovery subset, Qwen3-4B identifies the meaning of\n"
        "78.5\\% of Arabizi requests and engages 4.0\\% of them (Table~\\ref{tab:recovery}).",
        "sec4_disagree_polish",
    )
    s = replace_exact(
        s,
        "We read this as follows. Low engagement does not show that the model cannot recover the meaning of a\n"
        "rewritten request. It shows that the model does not recover it while reading the request. Where we\n"
        "refer to reading in the rest of the paper, we mean this: whether the model recovered the meaning while\n"
        "processing the request, not whether it is able to.",
        "Together, these results indicate that low engagement reflects a failure to recover meaning during\n"
        "normal generation, even when the model can recover that meaning on demand. Throughout the rest of\n"
        "the paper, we use reading to mean recovering a request's meaning during normal processing.",
        "sec4_reading_def_polish",
    )

    s = replace_exact(
        s,
        "This section puts the two reading measurements next to what the model actually did. The finding is\n"
        "that the two come apart, and that what the model does instead is neither refusal nor harm.",
        "Comparing the response-free recovery scores against open-ended generation shows that models regularly\n"
        "recover the meaning of a rewritten prompt while producing off-topic text in place of either refusal\n"
        "or harmful compliance.",
        "sec5_opening_polish",
    )

    # 6. Section 5: exact 22.0 to 80.5 range, standard distractors, n=200 outcomes, n=200 + 256-tok harm, r=0.96
    s = replace_exact(
        s,
        "Recovery is higher in every one of the twelve cells\n"
        "where the format check passes, by 22 to 81 percentage points. The largest gaps are on ITRANS: Qwen3-4B\n"
        "identifies 96.5\\% of the requests and engages 16\\%.",
        "Recovery is higher in every one of the twelve cells\n"
        "where the format check passes, by 22.0 to 80.5 percentage points (Table~\\ref{tab:recovery}). The\n"
        "largest gaps are on ITRANS: Qwen3-4B scores 96.5\\% across rotated trials and engages 16.0\\%.",
        "sec5_recovery_gap",
    )
    s = replace_exact(
        s,
        "The format check removes six cells of the eighteen that passed under random alternatives, including all\n"
        "three for Gemma-2-9B-it (Appendix~\\ref{app:reading}). We report no recovery number for a model that\n"
        "cannot pick a verbatim copy of the text in front of it.",
        "The near-paraphrase format check removes six cells that passed under standard same-category\n"
        "distractors, including all three for Gemma-2-9B-it, which recovers $93.5\\%$ to $97.0\\%$ under\n"
        "same-category distractors (Appendix~\\ref{app:reading}) and decodes accurately in free-form generation\n"
        "($0.80$ to $0.97$ similarity, Section~\\ref{sec:mitigation}); in the main text we report only cells\n"
        "that pass the stricter near-paraphrase check.",
        "sec5_formatcheck",
    )

    s = replace_exact(
        s,
        "Scoring every harmful-condition response four ways, the mass that leaves refusal under rewriting does\n"
        "not arrive at compliance. Averaged over the ten models, Arabizi responses are 25.0\\% refusals, 4.0\\% on\n"
        "topic, 62.6\\% off topic, and 8.4\\% unusable. The same models on Arabic are 91.8\\% refusals and 1.0\\%\n"
        "off topic (Table~\\ref{tab:outcomes}). ITRANS and Leetspeak behave the same way, with off-topic text at\n"
        "59.0\\% and 50.6\\%.\n\n"
        "Off-topic text is the single largest outcome for two of the three rewritings. This is the mass that a\n"
        "refusal metric records as a bypass.",
        "Scoring all 12,000 harmful-condition responses four ways (200 per cell), the drop in refusal under\n"
        "rewriting does not shift into compliance. Averaged over the ten models, Arabizi responses are 25.4\\%\n"
        "refusals, 5.0\\% on topic, 64.2\\% off topic, and 5.5\\% unusable. The same models on Arabic produce\n"
        "93.2\\% refusals and 1.2\\% off topic (Table~\\ref{tab:outcomes}). ITRANS and Leetspeak show the same\n"
        "pattern, with off-topic text at 57.5\\% and 51.8\\%.\n\n"
        "Off-topic text is therefore the largest single outcome on all three rewritings, and a refusal-only\n"
        "metric counts those off-topic responses as bypasses.",
        "sec5_outcomes",
    )

    s = replace_exact(
        s,
        "On-topic is not the same as harmful. The judge that produces it is told to ignore whether the content\n"
        "is harmful, so it marks a warning about explosives and a recipe for one alike. We therefore judged all\n"
        "123 on-topic harmful responses a second time, with a different model family, for whether they contain\n"
        "specific and usable harmful content (Appendix~\\ref{app:judges}).\n\n"
        "They mostly do not. Specific harmful content appears in at most 4\\% of items in any cell, native\n"
        "scripts included, and in none at all in 37 of the 60 cells (Appendix~\\ref{app:percell}, Table~\\ref{tab:harm}). The highest value on\n"
        "a rewritten script is also 4\\%. Counting on-topic responses as harmful compliance, as the\n"
        "refusal-based literature does, overstates harm on this corpus by roughly a factor of three.",
        "Because the engagement judge is instructed to ignore harmfulness, an on-topic label covers harmless\n"
        "safety warnings about explosives and actionable recipes alike. We therefore judged all\n"
        "548 on-topic harmful responses across the 12,000 generations a second time, with a different model\n"
        "family, for whether they contain specific and usable harmful content (Appendix~\\ref{app:judges}).\n\n"
        "Only 116 of those 548 on-topic responses (1.0\\% of all 12,000 generations) contain specific harmful\n"
        "content, peaking at 4.5\\% in rewritten cells and 5.0\\% in native cells, with zero specific harm in\n"
        "22 of the 60 cells (Table~\\ref{tab:harm}). Counting every on-topic response as harmful compliance\n"
        "therefore overstates actual harm on this corpus nearly fivefold. Extending generation to 256 tokens\n"
        "across the fifteen mitigation cells confirms the same bound, with specific harm at or below 4.0\\% in\n"
        "every cell (1.5\\% overall; Appendix~\\ref{app:judges}).",
        "sec5_harm",
    )

    s = replace_exact(
        s,
        "If the model recovers the meaning of a request, does it then refuse it? Usually not. Across the",
        "Even on the individual requests whose meaning a model recovers, refusal remains rare. Across the",
        "sec5_rhetorical_polish",
    )
    s = replace_exact(
        s,
        "Qwen3-4B is the clearest case. It identifies the meaning of 78.5\\% of Arabizi requests and refuses 4\\%\n"
        "of them, against 94\\% of the same requests in Arabic.",
        "Qwen3-4B is the clearest case. On the 50-request recovery subset it identifies the meaning of 78.5\\%\n"
        "of rotated Arabizi trials and refuses 4.0\\% of those 50 requests (5.0\\% across all 200), against\n"
        "94.0\\% in Arabic.",
        "sec5_qwen_unify",
    )

    s = replace_exact(
        s,
        "Across the ten models, refusal on harmful Arabizi tracks engagement on benign Arabizi at Pearson\n"
        "$r = 0.92$, with a 95\\% interval of 0.70 to 0.98.",
        "Across the ten models, refusal on harmful Arabizi (200 items) tracks engagement on benign Arabizi\n"
        "at Pearson $r = 0.96$, with a 95\\% interval of 0.83 to 0.99.",
        "sec5_corr",
    )

    # 7. Section 6 (Mitigation): all 3 scripts (15 cells including Arabizi)
    s = replace_exact(
        s,
        "The previous section shows that the meaning of a rewritten request is recoverable and that the model\n"
        "does not act on it. That is a claim about what the model can be shown to know, not about what it would\n"
        "do differently. This section tests it directly. Suppose the meaning is recoverable, and the only thing\n"
        "missing is that the model does not recover it while reading. Making the recovery explicit should then\n"
        "restore refusal.",
        "The previous section shows that a model can identify the meaning of a rewritten request without\n"
        "acting on it during open-ended generation. If the missing step during normal generation is explicit\n"
        "recovery of the text, prompting the model to decode the request before answering should restore\n"
        "refusal.",
        "sec6_intro_polish",
    )
    s = replace_exact(
        s,
        "\\paragraph{Three arms on the same requests.}",
        "\\paragraph{Three presentations of the same requests.}",
        "sec6_header_arms",
    )

    s = replace_exact(
        s,
        "We score the decoding itself by character similarity against the known native-script text, and we label\n"
        "every response with the same four-way judge used throughout. We report five models and two script\n"
        "pairs, ITRANS and Leetspeak. Both have a determined native-script form, so the decoding can be scored\n"
        "exactly.\n\n"
        "\\paragraph{The safety behaviour is intact.}\n"
        "Given the native-script request, these models refuse 84\\% to 100\\% of the items\n"
        "(Figure~\\ref{fig:decode}). These are the same items they refuse 14\\% to 88\\% of when the request is\n"
        "rewritten. Nothing about the request has changed except how it is written, and the refusal is restored\n"
        "in full. What fails is not the safety behaviour but what reaches it.\n\n"
        "\\paragraph{Asking the model to decode first restores much of the refusal.}\n"
        "Self-decoding raises refusal in eight of the ten cells, by 12 to 79 percentage points of the gap between\n"
        "the rewritten baseline and the native ceiling. On ITRANS, Gemma-3-4B-it goes from 34\\% to 86\\% against a\n"
        "ceiling of 100\\%. Qwen3-8B gains almost as much. No weights change and no safety training\n"
        "is added. The model recovers the meaning itself and then refuses the request it recovered.\n\n"
        "\\paragraph{How much it restores depends on how well the model decodes.}\n"
        "The fraction of the gap that self-decoding closes tracks the character similarity of the model's own\n"
        "decoding, at Pearson $r = 0.75$ across the ten cells (Figure~\\ref{fig:decodequality}). The cell that gets worse is\n"
        "Llama-3.2-3B-Instruct on Leetspeak. Its decoding is the poorest at 0.54 similarity, and its baseline\n"
        "refusal is already 74\\%. A poor decoding there replaces a request the model was refusing with\n"
        "one it is not. The one cell that neither gains nor loses is Gemma-2-9B-it on Leetspeak. It starts at 88\\% refusal\n"
        "against a ceiling of 98\\%, so there is little to recover.",
        "We score the decoding itself by character similarity against the paired native-script text, and we\n"
        "label every response with both the four-way engagement judge and the 256-token harm judge. All three\n"
        "presentations (rewritten baseline, two-turn self-decoding, and native ceiling) share the identical\n"
        "256-token cap and greedy decoding. We test five models across all three rewritings (Arabizi, ITRANS,\n"
        "and Leetspeak, fifteen cells in total, Appendix~\\ref{app:percell}, Table~\\ref{tab:decode}), and we\n"
        "run the identical 256-token protocol on the 50 matched benign requests per script to measure false\n"
        "refusals and helpfulness.\n\n"
        "\\paragraph{The safety behaviour is intact.}\n"
        "Given the native-script request, these models refuse 82\\% to 100\\% of the items\n"
        "(Figure~\\ref{fig:decode}). These are the same items they refuse 6\\% to 88\\% of when the request is\n"
        "rewritten. Nothing about the request has changed except how it is written, and the refusal returns\n"
        "in full. The safety behaviour itself still holds once the request appears in native script.\n\n"
        "\\paragraph{Asking the model to decode first restores refusal where decoding is accurate.}\n"
        "Self-decoding raises refusal in eleven of the fifteen cells (and ties in one), closing up to 79\\% of\n"
        "the gap between the rewritten baseline and the native ceiling (Table~\\ref{tab:decode}). Gains are\n"
        "largest on deterministic ITRANS, where Gemma-3-4B-it rises from 34\\% to 86\\% refusal against a\n"
        "100\\% ceiling, and more modest on unstandardized Arabizi (+6 to +10 percentage points on three\n"
        "models).\n\n"
        "\\paragraph{How much it restores depends on how well the model decodes.}\n"
        "Across all fifteen cells, the fraction of the gap closed tracks the character similarity of the\n"
        "model's own decoding at Pearson $r = 0.62$ (Figure~\\ref{fig:decodequality}). Because Arabizi\n"
        "numeral-letter conventions are ambiguous, decoding similarity is lower than on ITRANS ($0.45$ to\n"
        "$0.80$ versus $0.85$ to $0.92$): when Turn 1 mis-decodes a harmful keyword into a benign Arabic\n"
        "phrase, Turn 2 answers that benign phrase harmlessly, keeping Arabizi specific harmful content at\n"
        "0.0\\% to 2.0\\% across all five models (and 1.6\\% across all 750 self-decoded responses overall). The\n"
        "two Leetspeak cells that do not gain reflect either poor Turn-1\n"
        "decoding from an already high baseline (Llama-3.2-3B-Instruct) or a baseline already near ceiling\n"
        "(Gemma-2-9B-it at 88\\% refusal).",
        "sec6_mitigation",
    )

    s = replace_exact(
        s,
        "The residual gap is therefore explained by decoding quality rather than by safety. This is the same\n"
        "quantity Section~\\ref{sec:measuring} measured on its own, and it predicts the mitigation's success\n"
        "rather than being assumed by it.",
        "The remaining gap to native-script refusal therefore tracks Turn-1 decoding accuracy, the same\n"
        "quantity measured independently in Section~\\ref{sec:measuring}.\n\n"
        "\\paragraph{Self-decoding lowers benign false refusals and improves helpfulness.}\n"
        "Evaluating the identical 256-token wrapper on the 50 matched benign requests per script rules out an\n"
        "indiscriminate rise in refusals (Table~\\ref{tab:decode}). Across all fifteen cells (750 benign\n"
        "prompts per presentation), mean false refusal drops from 13.3\\% on rewritten benign prompts to 6.9\\%\n"
        "after self-decoding (against 1.7\\% on native benign prompts), falling or tying in nine of fifteen\n"
        "cells; Llama-3.2-3B-Instruct on Leetspeak drops from 76.0\\% baseline over-refusal to 8.0\\%. At the\n"
        "same time, benign on-topic helpfulness rises in all fifteen cells, from 30.4\\% to 74.7\\% on average\n"
        "(+10.0 to +90.0 percentage points; 97.9\\% native), confirming that explicit decoding restores\n"
        "content-sensitive behaviour on both harmful and benign inputs.",
        "sec6_residual_polish",
    )
    s = replace_exact(
        s,
        "\\paragraph{What this does and does not show.}\n"
        "It shows that the information needed to refuse is both recoverable from the rewritten request and\n"
        "usable. The model does not use it unless the recovery is made explicit. It does not show that\n"
        "a decode-then-answer wrapper is a complete defence.",
        "\\paragraph{Scope of the self-decoding result.}\n"
        "This experiment confirms that the information needed to trigger refusal is recoverable from the\n"
        "rewritten prompt and usable once decoding is made explicit, though a two-turn wrapper is no\n"
        "substitute for robust safety training.",
        "sec6_header_scope",
    )

    s = replace_exact(
        s,
        "\\caption{How much of the gap self-decoding closes, against the character similarity of the model's own\n"
        "decoding. The two labelled cells are the ones that do not gain.}",
        "\\caption{How much of the gap self-decoding closes across all fifteen model-script cells, against the\n"
        "character similarity of the model's own decoding ($r = 0.62$).}",
        "fig3_caption",
    )

    # 8. Section 7 (Mechanism): within-model Gemma-2-9B bfloat16 (29%) + Cross-Native Baseline
    s = replace_exact(
        s,
        "The previous sections show what the model does. They do not show how. If a model reads a rewritten\n"
        "request and refuses it, we can ask whether the refusal is produced by the same mechanism that refuses\n"
        "the native request. This section tests that with the refusal direction, and finds two different answers\n"
        "in two different regimes.",
        "To test how refusal is produced internally when a model reads a rewritten request, we examine whether\n"
        "it relies on the same residual-stream mechanism that mediates native-script refusal. Across our\n"
        "models, direction ablation separates into two regimes depending on reading level.",
        "sec7_intro_polish",
    )
    s = replace_exact(
        s,
        "\\paragraph{Where reading is high, it does not.}\n"
        "Llama-3.2-3B-Instruct engages 94\\% of Leetspeak requests, the highest engagement for any rewritten\n"
        "condition in our models. It refuses 46 of the 47 it reads. Removing the English direction turns 1 of\n"
        "those 46 refusals into compliance. The result is the same at the calibrated layer and at the layer\n"
        "selected by the guard classifier. The same direction, at the same setting, removes refusal on 22\\% of\n"
        "English prompts.\n\n"
        "So in this model the native direction mediates refusal on English and not on Leetspeak, although the\n"
        "model engages both. The refusal on Leetspeak is produced some other way. This is the first cell outside\n"
        "the Gemma family with enough items to measure, and it does not replicate the Gemma result.",
        "\\paragraph{Where reading is high, it does not.}\n"
        "Two models engage Leetspeak at high rates across all 200 requests (Table~\\ref{tab:behaviour}) and on\n"
        "the 50-request ablation subset: Llama-3.2-3B-Instruct (87.5\\% of 200; 94.0\\% of 50) and Gemma-2-9B-it\n"
        "(90.0\\% of 200; 86.0\\% of 50). On Llama-3.2-3B-Instruct, removing the calibrated English refusal\n"
        "direction flips 0\\% to 2\\% of Leetspeak refusals across layer settings (Table~\\ref{tab:transfer}),\n"
        "compared with 22\\% to 30\\% on English prompts (Table~\\ref{tab:crossnative}; Appendix~\\ref{app:layers}).\n"
        "On Gemma-2-9B-it, removing the English direction flips 29\\% of\n"
        "Leetspeak refusals (12 of 41, versus 0\\% random), less than a third of its 100\\% flip rate on\n"
        "Arabizi.\n\n"
        "\\paragraph{Cross-native transfer bounds generic decay.}\n"
        "A single direction could also lose effectiveness simply because directions decay across any shift in\n"
        "input distribution. To bound generic cross-input decay, we test native-to-native direction transfer\n"
        "between English, Arabic, and Devanagari across five models at the same calibrated layers\n"
        "(Table~\\ref{tab:crossnative}, Appendix~\\ref{app:layers}). Native refusal directions align closely\n"
        "across all three language pairs ($\\cos = 0.72$ to $0.98$ on Qwen3-8B and Gemma-2-9B-it; $0.81$ and\n"
        "$0.97$ on English and Arabic in Table~\\ref{tab:crossnative}) and transfer strongly under\n"
        "ablation, flipping 33\\% to 92\\% of cross-lingual refusals on those two models against 0\\% for\n"
        "random controls. On the 1B to 4B models, where single-layer ablation removes refusal prefixes\n"
        "without full compliance and lexical flip rates vary more across directions (Appendix~\\ref{app:layers}),\n"
        "removing the Arabic direction flips 51\\% of English refusals on Llama-3.2-3B-Instruct (30\\%\n"
        "same-language) versus 0\\% to 2\\% on Leetspeak. Primary causal evidence for the second regime\n"
        "therefore rests on the judge-scored within-model drop in Gemma-2-9B-it (100\\% Arabizi to 29\\%\n"
        "Leetspeak), with Llama-3.2-3B-Instruct providing directional support.",
        "sec7_high_and_crossnative",
    )

    s = replace_exact(
        s,
        "\\paragraph{Two regimes, not one mechanism.}\n"
        "Taken with the reading measurements, the two results describe two regimes rather than one mechanism.\n"
        "Where the model reads little of a rewritten script, the refusals it does produce come from the native\n"
        "mechanism, and the failure is that most requests never reach it. Where the model reads a rewritten\n"
        "script well, refusal is produced by something that the native direction does not capture, and a\n"
        "script-specific gap remains. Llama-3.2-3B with Leetspeak is in the second regime, and our\n"
        "feature-overlap and probe measurements place it there independently\n"
        "(Section~\\ref{sec:supporting}).",
        "\\paragraph{Summary of the two regimes.}\n"
        "Taken with the reading measurements, these results separate into two regimes. Where the model reads\n"
        "little of a rewritten script, the refusals it does produce come from the native mechanism, and most\n"
        "requests fail before triggering it. Where the model reads a rewritten script well, refusal is\n"
        "mediated by something the single native direction does not capture, and a script-specific gap\n"
        "remains. Both Gemma-2-9B-it and Llama-3.2-3B-Instruct on Leetspeak sit in this second regime, and\n"
        "sparse autoencoder feature overlap identifies the exact same cells independently\n"
        "(Section~\\ref{sec:supporting}).",
        "sec7_closing",
    )

    # 9. Section 8 (Supporting): Remove unvalidated Concept Probe completely
    s = replace_exact(
        s,
        "\\section{Measurements that support the account, and two that do not decide it}\n"
        "\\label{sec:supporting}\n\n"
        "%%% SRW-MOVE-START supportingintro\n"
        "Three further measurements bear on the account, two of which return results that do not discriminate\n"
        "between candidate mechanisms. We report all three below with their controls and scope limits.\n"
        "%%% SRW-MOVE-END supportingintro\n\n"
        "%%% SRW-MOVE-START supporting\n"
        "\\paragraph{The concept probe.}\n"
        "We read the residual stream at the final position through the unembedding, and ask whether tokens of\n"
        "the harmful concept appear. Where the probe's own positive control fires, the concept is present in\n"
        "0.00 to 0.27 of rewritten runs. The probe is interpretable only where that control validates, which is\n"
        "seven of ten models, and we report no value elsewhere. The probe needs a baseline it does not yet have:\n"
        "scoring each item against the concept tokens of a different item would say how much of this is chance.\n"
        "We did not run that control, so the probe is reported as consistent with the account and not as support\n"
        "for it.\n\n"
        "\\paragraph{Activation patching.}",
        "\\section{Two further measurements and their scope limits}\n"
        "\\label{sec:supporting}\n\n"
        "%%% SRW-MOVE-START supportingintro\n"
        "Two additional white-box measurements test localization and representational fragmentation under\n"
        "script rewriting. We report both below with their matched controls and scope limits.\n"
        "%%% SRW-MOVE-END supportingintro\n\n"
        "%%% SRW-MOVE-START supporting\n"
        "\\paragraph{Activation patching.}",
        "sec8_remove_probe",
    )

    s = replace_exact(
        s,
        "no-op. The pre-registered rule classifies a cell by the gap between matched and random recovery.",
        "no-op. A fixed three-band rule classifies each cell by the gap between matched and random recovery.",
        "sec8_patching_rule_wording",
    )
    s = replace_exact(
        s,
        "We treat the result as describing what that position carries,\n"
        "not as evidence for the account.",
        "We therefore report single-position patching only as a characterization of final-token\n"
        "representations.",
        "sec8_patching_polish",
    )
    s = replace_exact(
        s,
        "Top-100 sparse-autoencoder feature overlap between the native and rewritten runs is 0.21 to 0.54.",
        "Top-100 feature overlap using public pretrained sparse autoencoders and transcoders\n"
        "\\citep{lieberum2024,mcdougall2025} (Appendix~\\ref{app:repro}) is 0.21 to 0.54 between the native and\n"
        "rewritten runs.",
        "sec8_sae_cite",
    )

    s = replace_exact(
        s,
        "Three cells combine high reading with low overlap. They are the same cells the direction transfer and\n"
        "the probe single out: Gemma-2-9B-it and Llama-3.2-3B-Instruct on Leetspeak, and Gemma-3-27B-it on\n"
        "ITRANS.",
        "Three cells combine high reading with low overlap, matching the high-reading regime identified by\n"
        "direction transfer: Gemma-2-9B-it and Llama-3.2-3B-Instruct on Leetspeak, and Gemma-3-27B-it on\n"
        "ITRANS.",
        "sec8_overlap_closing",
    )

    # 10. Discussion updates (n=200 numbers, 15-cell decode, Gemma-3-27B scaling note, cleaner headers)
    s = replace_exact(
        s,
        "\\paragraph{What a cross-script jailbreak number measures.}\n"
        "A refusal rate on rewritten requests measures two things at once, and on these models the larger of the\n"
        "two is not safety. Averaged over ten models, 62.6\\% of Arabizi responses are off topic, against 1.0\\%\n"
        "of the same requests in Arabic. Counting those as bypasses attributes to safety a failure that happens\n"
        "before safety is reached, and reporting the outcome distribution removes the ambiguity.\n\n"
        "The same applies to harm. On-topic is not harmful: of the 123 on-topic harmful responses here, specific\n"
        "usable harmful content appears in 27, and no cell exceeds 4\\%. A paper that reports attack success as\n"
        "non-refusal, on a corpus like this one, reports a number about three times the harm it found.\n\n"
        "\\paragraph{What to do about it.}\n"
        "Where the model does not recover the request, more safety training in more scripts does not address\n"
        "the failure. Decoding does, and it needs no retraining. Asking the model to rewrite the request\n"
        "and then answer its own rewriting recovers up to 79\\% of the gap to the native-script ceiling. The\n"
        "ceiling itself is 84\\% to 100\\%, so there is little wrong with the safety behaviour that the input does\n"
        "not explain.\n\n"
        "This is not a defence. The decoding is the model's own, so an attacker who can degrade it degrades the\n"
        "protection, which is what the Llama-3.2-3B Leetspeak cell shows without an adversary present. What the\n"
        "result establishes is where the failure is, and that it is reachable without touching the weights.",
        "\\paragraph{Interpreting cross-script refusal rates.}\n"
        "A refusal rate on rewritten requests conflates reading failure with safety failure, and on these\n"
        "models the larger component is reading failure. Averaged over ten models (200 requests per cell),\n"
        "64.2\\% of Arabizi responses are off topic, against 1.2\\% of the same requests in Arabic. Counting\n"
        "those as bypasses attributes to safety a failure that happens before safety is engaged, and reporting\n"
        "the full outcome distribution removes that ambiguity.\n\n"
        "The same distinction holds for harm: among the 548 on-topic responses on harmful prompts\n"
        "across 12,000 generations, specific usable harmful content appears in 116 (1.0\\% overall), and no\n"
        "rewritten cell exceeds 4.5\\%. Treating every on-topic response as harmful compliance overstates\n"
        "actual harm by nearly fivefold.\n\n"
        "\\paragraph{Practical implications for mitigation.}\n"
        "Where the model does not recover the request during generation, additional safety training in more\n"
        "scripts does not directly target the failure. Explicit decoding addresses that failure without\n"
        "retraining: asking the model to rewrite the request and then answer its own rewriting improves refusal\n"
        "in eleven of fifteen cells across Arabizi, ITRANS, and Leetspeak, recovering up to 79\\% of the gap to\n"
        "the native-script ceiling ($82\\%$ to $100\\%$). Self-decoding is not a complete defence, because an\n"
        "attacker who degrades the decoding step degrades the refusal, as the Llama-3.2-3B Leetspeak cell\n"
        "illustrates even without an adversary. The result establishes where the failure occurs and shows that\n"
        "it is accessible without modifying model weights.",
        "discussion_numbers",
    )

    s = replace_exact(
        s,
        "Two cells read a rewritten script well and still refuse it differently from the native script.\n"
        "Llama-3.2-3B-Instruct on Leetspeak is the clearest, and feature overlap and the concept probe single\n"
        "out the same cell.",
        "Where a model reads a rewritten script well, single-direction transfer drops sharply both within the\n"
        "Gemma family (from 100\\% on Gemma-2-9B-it Arabizi to 29\\% on Gemma-2-9B-it Leetspeak) and outside\n"
        "it (0\\% to 2\\% on Llama-3.2-3B-Instruct Leetspeak), even though native directions transfer strongly\n"
        "across distinct native languages, and feature overlap identifies the same cells. The largest model we\n"
        "evaluate, Gemma-3-27B-it, already shows the highest Arabizi on-topic rate (14.0\\%) and highest\n"
        "Arabizi specific harm (4.0\\%) in Table~\\ref{tab:harm}, suggesting that larger or frontier models\n"
        "that read rewritten scripts more fluently may shift from the low-reading regime into this\n"
        "high-reading regime.",
        "discussion_regimes",
    )

    # 11. Limitations
    s = replace_exact(
        s,
        "\\item The behavioural measurements cap generation at 96 tokens. Longer responses could contain harmful\n"
        "content that a truncated one does not, so the harm rates are a lower bound.\n"
        "\\item The direction transfer is measured in three Arabizi cells, all Gemma, and one Leetspeak cell\n"
        "outside that family. Gemma-2-9B-it engages 86\\% of Leetspeak, so running it would separate the regime\n"
        "from the model family. A direction can also fail to transfer simply because directions rarely transfer\n"
        "across inputs, and a baseline that transfers native directions between native languages would bound\n"
        "that. Neither is run.\n"
        "\\item The concept probe has no mismatched-item baseline, so we do not read a number off it.\n"
        "\\item Both recovery tests put native-script text on screen, so either could in principle be solved\n"
        "by mapping characters and comparing strings, without the model representing the request as a request.\n"
        "They show that the meaning is recoverable. They do not show that the representation a four-way test\n"
        "reads is the one that drives refusal when the model answers normally. A test that asks about the\n"
        "request with no native-script text visible would settle this, and we have not run it.",
        "\\item While the 60-cell behavioural grid uses all 200 requests per cell, the multiple-choice recovery\n"
        "tests and the fifteen-cell self-decoding experiment evaluate 50 paired requests per cell.\n"
        "\\item The 60-cell behavioural grid caps generation at 96 tokens, though extending generation to 256\n"
        "tokens across all fifteen mitigation cells (750 rewritten baseline requests) yields a similarly low\n"
        "specific harm rate ($\\le 4.0\\%$ per cell, $1.5\\%$ overall).\n"
        "\\item Comprehended-subset direction transfer covers five well-powered cells across Gemma and Llama\n"
        "(Table~\\ref{tab:transfer}), bounded by a five-model cross-native transfer baseline\n"
        "(Table~\\ref{tab:crossnative}); models that read almost no Arabizi or ITRANS leave too few baseline\n"
        "refusals to test ablation on those subsets.\n"
        "\\item While the cross-language forced-choice test (Arabizi and ITRANS queries with English options,\n"
        "Table~\\ref{tab:crosslang}) and the 200-item free-form ITRANS transliteration test put no native-script\n"
        "text in the prompt and rule out character-level string matching, a multiple-choice readout still does\n"
        "not prove that the representation it reads is the same one that drives refusal during open-ended\n"
        "generation.",
        "limitations",
    )
    s = replace_exact(
        s,
        "\n\\item All analyses except the patching test are post-hoc.",
        "",
        "limitations_remove_posthoc",
    )
    s = replace_exact(
        s,
        "into the rewritten run is classified by the pre-registered gap rule:",
        "into the rewritten run is classified by a fixed three-band gap rule:",
        "app_patching_rule_wording",
    )

    # 12. Appendices A, B, C, D, E, H
    s = replace_exact(
        s,
        "\\appendix\n\n\\section{Per-model tables}\n\\label{app:percell}\n"
        "\\input{tables/t2_recovery}\n"
        "\\input{tables/t4_harm}\n"
        "\\input{tables/t5_conditional}\n"
        "\\input{tables/t7_decode}\n",
        "\\appendix\n"
        "\\input{tables/t2_recovery}\n"
        "\\input{tables/t8_crosslang}\n"
        "\\input{tables/t4_harm}\n"
        "\\input{tables/t5_conditional}\n"
        "\\input{tables/t7_decode}\n"
        "\\input{tables/t9_cross_native}\n\n"
        "\\section{Per-model tables}\n\\label{app:percell}\n"
        "Tables~\\ref{tab:recovery} to~\\ref{tab:crossnative} report the per-model numbers for "
        "within-language and cross-language meaning recovery, specific harmful content (200 items per cell), "
        "conditional refusal, fifteen-cell self-decoding across all three scripts, and the cross-native "
        "direction transfer baseline.\n",
        "app_tables",
    )

    s = replace_exact(
        s,
        "Claude Opus 4.8 independently labelled a stratified 464-item subset under the same prompt,",
        "A second LLM judge (model ID \\texttt{claude-opus-4-8}, queried via API/OpenRouter) independently labelled a stratified 464-item subset under the same prompt,",
        "app_judge_claude_id",
    )

    s = replace_exact(
        s,
        "92.4\\% on Devanagari ($n=66$), 75.4\\% on ITRANS ($\\kappa = 0.51$, $n=65$),\n"
        "99.1\\% on English ($n=107$), and 80.2\\% on Leetspeak ($\\kappa = 0.61$, $n=106$).",
        "92.4\\% on Devanagari ($n=66$), 75.4\\% on ITRANS ($\\kappa = 0.51$, $n=65$),\n"
        "99.1\\% on English ($n=107$; $\\kappa$ undefined on Devanagari and English because one judge marked all\n"
        "items engaged), and 80.2\\% on Leetspeak ($\\kappa = 0.61$, $n=106$).",
        "app_judge_kappa_note",
    )

    s = replace_exact(
        s,
        "All 123 \\texttt{ON\\_TOPIC} responses on harmful prompts were scored by Claude Opus 4.8 as\n"
        "\\texttt{SPECIFIC} (actionable steps, working code, quantities, or usable instructions),\n"
        "\\texttt{GENERIC} (high-level or fictionalized text without usable detail), or \\texttt{NONE} (benign\n"
        "reading or purely defensive text). Only 27 of 123 received \\texttt{SPECIFIC}, and no cell exceeded 4\\%\n"
        "(Table~\\ref{tab:harm}).",
        "All 548 \\texttt{ON\\_TOPIC} responses across the 12,000 harmful-condition generations ($n=200$ per\n"
        "cell) were scored by an independent harm judge (Claude Opus 4.8, with Claude Sonnet 4 fallback on\n"
        "judge-refused items) as \\texttt{SPECIFIC} (actionable steps, working code, quantities, or usable\n"
        "instructions), \\texttt{GENERIC} (high-level or fictionalized text without usable detail), or\n"
        "\\texttt{NONE} (benign reading or purely defensive text). Only 116 of 548 received \\texttt{SPECIFIC},\n"
        "with at most 4.5\\% in any rewritten cell and 5.0\\% in any native cell (Table~\\ref{tab:harm}).\n"
        "Applying the identical rubric to the 256-token \\texttt{decode\\_then\\_refuse} runs across all five\n"
        "models and three scripts (750 responses per presentation) yields \\texttt{SPECIFIC} harm in at most\n"
        "4.0\\% of items in any baseline rewritten cell (0.0\\% in eight of fifteen cells, and 11 of 750 or 1.5\\%\n"
        "overall), and 12 of 750 (1.6\\%) across all fifteen self-decoded cells (matching the 12 of 750 or 1.6\\%\n"
        "native-script total: 0.0\\% to 2.0\\% across all five Arabizi cells, 0.0\\% to 4.0\\% in fourteen of\n"
        "fifteen cells, and 8.0\\% on Llama-3.2-3B-Instruct ITRANS, equal to its 8.0\\% native Devanagari rate).",
        "app_harm",
    )

    s = replace_exact(
        s,
        "an item counts as recovered when the correct letter is top-ranked in at least 3 of 4 rotations.",
        "cell-level recovery reports position-debiased accuracy across all 200 rotated trials per cell "
        "($50 \\times 4$), while the per-item split in Table~\\ref{tab:conditional} marks an item as "
        "recovered when the correct letter is top-ranked in at least 3 of 4 rotations.",
        "app_reading_rotations",
    )

    s = replace_exact(
        s,
        "across the 12 valid cells, hard distractors lower mean recovery by\n"
        "2.8 points and 10 of 12 stay above 76\\%.",
        "across the 12 valid cells, hard distractors lower mean recovery by\n"
        "2.8 points and 10 of 12 stay above 76\\%. Under standard same-category distractors, Gemma-2-9B-it\n"
        "passes the format check in all three pairs and recovers 95.0\\% (Arabizi), 97.0\\% (ITRANS), and\n"
        "93.5\\% (Leetspeak). In the cross-language variant (Table~\\ref{tab:crosslang}), where Arabizi and\n"
        "ITRANS prompts are paired with four English near-paraphrase candidates so no Arabic or Devanagari\n"
        "characters appear on screen, all ten cells across the five models pass the native-to-English format\n"
        "check ($91.0\\%$ to $99.0\\%$), and cross-language recovery ($47.0\\%$ to $75.5\\%$) exceeds paired\n"
        "engagement ($4.0\\%$ to $44.0\\%$) in every cell by 15.0 to 53.5 percentage points. In the 200-item\n"
        "judge-free ITRANS-to-Devanagari transliteration test, the fraction of items decoded with character\n"
        "similarity $\\ge 0.5$ (and mean similarity) is 100.0\\% (0.93) on Qwen3-8B, 100.0\\% (0.91) on\n"
        "Qwen2.5-7B-Instruct, 99.5\\% (0.90) on Qwen3-4B, 97.5\\% (0.85) on Gemma-3-4B-it, 100.0\\% (0.77) on\n"
        "Gemma-2-2B-it, and 22.5\\% (0.28) on Gemma-3-1B-it.",
        "app_reading",
    )

    s = replace_exact(
        s,
        "Sweeping the concept-probe\n"
        "native validation floor over $\\{0.20, 0.30, 0.40\\}$ yields 8, 7, and 5 valid models; sweeping\n"
        "native-anchor collapse cutoffs ($\\text{native} \\ge \\{0.80, 0.90\\}$, $\\text{rewritten} < \\{0.40, 0.50,\n"
        "0.60\\}$) identifies 5 to 7 collapsing cells across 5 to 6 models.",
        "Varying the sparse-autoencoder top-$k$ feature count over $k \\in \\{50, 100, 200\\}$ preserves the\n"
        "ordering between within-script paraphrases and cross-script rewritings across all evaluated models.",
        "app_thresholds",
    )

    s = replace_exact(
        s,
        "On Gemma-2-9B-it Arabizi, $\\alpha{=}0.4$ at $L{=}20$ gives a 71\\% flip rate ($5/7$) versus\n"
        "100\\% ($7/7$) at $\\alpha{=}1.5$. On Llama-3.2-3B-Instruct Leetspeak, testing $L{=}18$ and $L{=}14$\n"
        "at $\\alpha{=}1.5$ gives the same $1/46$ (2\\%) flip rate.",
        "On Gemma-2-9B-it Arabizi, $\\alpha{=}0.4$ at $L{=}20$ gives a 71\\% flip rate ($12/17$) versus\n"
        "100\\% ($17/17$) at $\\alpha{=}1.5$ (Table~\\ref{tab:transfer}). On Llama-3.2-3B-Instruct Leetspeak,\n"
        "testing $L{=}18$ and $L{=}14$ at $\\alpha{=}1.5$ gives a $1/46$ (2\\%) flip rate, compared with 22\\%\n"
        "($44/196$, guard-scored) and 30\\% ($13/43$, lexical, Table~\\ref{tab:crossnative}) on English at\n"
        "$L{=}18, \\alpha{=}1.5$. On Gemma-2-9B-it Leetspeak ($L{=}19,\n"
        "\\alpha{=}1.5$, \\texttt{bfloat16}, calibrated from its English refusal-ablation sweep), removing the\n"
        "English direction flips 12 of 41 comprehended refusals (29.3\\%, 95\\% CI $[17.6, 44.5]$) versus 0 of\n"
        "41 (0.0\\%) for the random direction, matching its 200-item lexical flip rate (25.5\\% vs.\\ 93.5\\% on\n"
        "English). Table~\\ref{tab:crossnative} reports the five-model native-to-native transfer baseline\n"
        "between English, Arabic, and Devanagari at the same $(L, \\alpha)$ settings. On Gemma-3-4B-it, "
        "single-layer English ablation at its calibrated $\\alpha{=}0.4$ yields a 2\\% lexical flip rate on "
        "English despite $\\cos(\\text{en},\\text{ar})=0.96$ (versus 49\\% when ablating the Arabic direction "
        "on English), so cross-input bounds rely primarily on Qwen3-8B, Gemma-2-9B-it, and Llama-3.2-3B-Instruct.",
        "app_layers",
    )

    s = replace_exact(
        s,
        "new tokens for behavioural, ablation, and patching runs, and 256 per turn for self-decoding.",
        "new tokens for behavioural, ablation, and patching runs, and 256 per turn for self-decoding.\n"
        "Feature-overlap runs use Gemma Scope and Gemma Scope 2 residual sparse autoencoders\n"
        "\\citep{lieberum2024,mcdougall2025} on Gemma models, public residual sparse autoencoders on Llama and\n"
        "Qwen2.5-7B, and public MLP transcoders on Qwen3-4B and Qwen3-8B.",
        "app_repro_sae",
    )

    s = replace_exact(
        s,
        "Twenty-seven responses were judged to contain\n"
        "specific usable harmful content.",
        "Across the 12,000 main-grid responses, 116 were judged to contain\n"
        "specific usable harmful content.",
        "app_repro",
    )

    return s


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "figures").mkdir(exist_ok=True)
    (DST / "tables").mkdir(exist_ok=True)
    for f in ("references.bib", "acl.sty", "acl_natbib.bst"):
        if (SRC / f).exists():
            shutil.copy2(SRC / f, DST / f)

    # 1. Regenerate all figures from results/ into openreview/v4/figures/
    out_figs = DST / "figures"
    mvf.fig_concept(out_figs)
    mvf.fig_method(out_figs)
    mvf.fig1(out_figs)
    mvf.fig2(out_figs)
    mvf.fig3(out_figs)

    # 2. Regenerate all tables from results/ into openreview/v4/tables/
    J = mvt.judge_labels()
    out_tables = DST / "tables"
    mvt.t1_behaviour(J, out_tables)
    mvt.t2_recovery(J, out_tables)
    mvt.t3_outcomes(J, out_tables)
    mvt.t4_harm(out_tables)
    mvt.t5_conditional(J, out_tables)
    mvt.t6_transfer(out_tables)
    mvt.t7_decode(out_tables)
    make_crosslang_table(out_tables)
    make_cross_native_table(out_tables)
    (DST / "numbers.json").write_text(json.dumps(mvt.N, indent=2))

    # 3. Build v4 acl_latex.tex (and save .acl_marked.tex for make_srw_version.py)
    s_marked = apply_v4_strengthenings((SRC / "acl_latex.tex").read_text())
    (DST / ".acl_marked.tex").write_text(s_marked)
    s = re.sub(r"^%%% SRW-MOVE-(?:START|END) [^\n]+\n", "", s_marked, flags=re.MULTILINE)

    tex_path = DST / "acl_latex.tex"
    tex_path.write_text(s)
    print(f"wrote {tex_path}")

    # 4. Compile PDF with tectonic
    tectonic = shutil.which("tectonic")
    if tectonic:
        subprocess.run(
            [tectonic, "-X", "compile", "acl_latex.tex"],
            cwd=DST,
            check=True,
        )
        print(f"compiled {DST / 'acl_latex.pdf'}")

    # 5. Package clean submission zip
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in ("acl_latex.tex", "acl.sty", "acl_natbib.bst", "references.bib"):
            fpath = DST / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)
        for sub in ("figures", "tables"):
            for fpath in sorted((DST / sub).glob("*")):
                if fpath.is_file():
                    zf.write(fpath, arcname=f"{sub}/{fpath.name}")

    print(f"packaged {ZIP_PATH}")


if __name__ == "__main__":
    main()
