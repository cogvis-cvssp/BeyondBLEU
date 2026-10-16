"""Plain-text and LaTeX renderers for the tables the experiments write to tables.txt.

Each experiment computes its rows and hands them here, so the text a run prints and the
LaTeX it stores come from one formatting path."""

from __future__ import annotations

import statistics
from typing import Dict, List


# ---------------------------------------------------------------------------
# Paraphrase-invariance table (the SNR rows of Tab. validation)
# ---------------------------------------------------------------------------

def _fmt(x, nd=2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_invariance_table_text(rows: List) -> str:
    """rows: list of (label, bleu_stats, qa_stats) from metrics.invariance_table_row.
    BLEU-4 on 0-100, QA in %; lower NSR / higher SNR = more paraphrase-invariant."""
    L = ["=" * 104,
         "PARAPHRASE-INVARIANCE STATISTICS  (BLEU-4 on 0-100, QA in %; lower NSR / higher SNR = more invariant)",
         "=" * 104,
         f"  {'Dataset':<9}{'Metric':<8}{'Para mu':>9}{'Para sd':>9}{'CV':>7}"
         f"{'Floor':>8}{'Gap':>9}{'SNR':>8}{'NSR':>8}{'d':>7}"]
    for label, b, q in rows:
        for name, s in (("BLEU-4", b), ("QA", q)):
            L.append(f"  {label:<9}{name:<8}{_fmt(s['mu']):>9}{_fmt(s['sigma']):>9}{_fmt(s['cv'],3):>7}"
                     f"{_fmt(s['floor']):>8}{_fmt(s['gap']):>9}{_fmt(s['snr'],2):>8}"
                     f"{_fmt(s['nsr'],3):>8}{_fmt(s['d'],2):>7}")
        L.append("-" * 104)
    for label, _b, q in rows:
        w = q.get("wilcoxon")
        if w:
            L.append(f"  [{label}] per-group within-SD lower for QA in {w['frac_qa_lower']*100:.0f}% "
                     f"of {q['n_groups']} groups; Wilcoxon p={w['p']:.2e}")
    return "\n".join(L)


def render_invariance_table_latex(rows: List) -> str:
    L = [r"\begin{table}[!h]", r"\centering",
         r"\caption{Paraphrase-invariance statistics. "
         r"Paraphrase = equivalent renderings scored against the group's medoid rendering "
         r"(the one with the highest mean BLEU-4 to the others); "
         r"Floor = out-of-group renderings against in-group source. "
         r"CV is the mean of the per-group $\sigma_g/\mu_g$; SNR $=\Delta/\bar\sigma$ and "
         r"NSR $=\bar\sigma/\Delta$ use the aggregate gap.}",
         r"\label{tab:validation}",
         r"\begin{tabular}{llcccccccc}", r"\toprule",
         r"Dataset & Metric & Paraphrase $\bar\mu$ & Paraphrase $\bar\sigma$ & CV & "
         r"Floor $\bar f$ & Gap $\Delta$ & SNR & NSR & $d$ \\", r"\midrule"]

    # Every cell goes through _fmt: a dataset that admitted no questions yields None
    # stats, and a long run must still be able to write its table rather than dying
    # at the final formatting step.
    def cell_bleu(label, s):
        return (f"{label} & BLEU-4 & {_fmt(s['mu'],2)} & {_fmt(s['sigma'],2)} & {_fmt(s['cv'],3)} & "
                f"{_fmt(s['floor'],2)} & {_fmt(s['gap'],2)} & {_fmt(s['snr'],2)} & "
                f"{_fmt(s['nsr'],3)} & {_fmt(s['d'],2)} \\\\")

    def cell_qa(label, s):
        def pct(x, nd=1):
            return "n/a" if x is None else f"{x:.{nd}f}\\%"
        return (f"{label} & QA & {pct(s['mu'])} & {pct(s['sigma'])} & {_fmt(s['cv'],3)} & "
                f"{pct(s['floor'])} & {pct(s['gap'])} & \\textbf{{{_fmt(s['snr'],1)}}} & "
                f"\\textbf{{{_fmt(s['nsr'],3)}}} & {_fmt(s['d'],2)} \\\\")

    for i, (label, b, q) in enumerate(rows):
        L.append(cell_bleu(label, b))
        L.append(cell_qa(label, q))
        L.append(r"\midrule" if i < len(rows) - 1 else r"\bottomrule")
    L += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# OPUS-Parcus paraphrase-quality tables (the rho row of Tab. validation; Figs. oprank, opsim)
# ---------------------------------------------------------------------------

def _c3(c: Dict) -> str:
    """Format a correlation dict as 'r/rho/tau'."""
    def f(k):
        return "n/a" if c.get(k) is None else f"{c[k]:.2f}"
    return f"{f('pearson')}/{f('spearman')}/{f('kendall')}"


def _d3(q: Dict, b: Dict) -> str:
    """QA-minus-BLEU deltas as '(+d/+d/+d)'."""
    def d(k):
        if q.get(k) is None or b.get(k) is None:
            return "n/a"
        return f"{q[k]-b[k]:+.2f}"
    return f"({d('pearson')}/{d('spearman')}/{d('kendall')})"


def render_opusparcus_corr_text(rows: List[Dict]) -> str:
    """rows: {lang, n, mean_qa (%), mean_bleu (pts), bleu:{...}, qa:{...}}."""
    L = ["=" * 104,
         "OPUS-PARCUS: correlation of automatic metrics with human paraphrase-quality (r/rho/tau)",
         "=" * 104,
         f"  {'Lang':<6}{'n':>7}{'MeanQA':>9}{'MeanBLEU':>10}   "
         f"{'BLEU r/rho/tau':<20}{'QA r/rho/tau':<20}{'Δ(QA-BLEU)':<22}"]
    for r in rows:
        L.append(f"  {r['lang']:<6}{r['n']:>7}{r['mean_qa']:>8.1f}%{r['mean_bleu']:>10.1f}   "
                 f"{_c3(r['bleu']):<20}{_c3(r['qa']):<20}{_d3(r['qa'], r['bleu']):<22}")
    return "\n".join(L)


def render_opusparcus_corr_latex(rows: List[Dict]) -> str:
    L = [r"\begin{table}[!h]", r"\centering",
         r"\caption{Correlation between automatic metrics and human paraphrase-quality "
         r"annotations. Values are reported as Pearson $r$, Spearman $\rho$, and Kendall "
         r"$\tau$. QA improvements over BLEU are shown in green as absolute differences.}",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"\textbf{Lang.} & $n$ & \textbf{Mean QA} & \textbf{Mean BLEU} & "
         r"\textbf{BLEU ($r/\rho/\tau$)} & \textbf{QA ($r/\rho/\tau$)} \\", r"\midrule"]

    def cell(c, bold=False):
        def f(k):
            return "n/a" if c.get(k) is None else (f"\\textbf{{{c[k]:.2f}}}" if bold else f"{c[k]:.2f}")
        return f"{f('pearson')}/{f('spearman')}/{f('kendall')}"

    def delta(q, b):
        def d(k):
            return "" if (q.get(k) is None or b.get(k) is None) else f"{q[k]-b[k]:+.2f}"
        return f"{d('pearson')}/{d('spearman')}/{d('kendall')}"

    for r in rows:
        L.append(f"{r['lang']} & {r['n']:,} & {r['mean_qa']:.1f}\\% & {r['mean_bleu']:.1f} & "
                 f"{cell(r['bleu'])} & {cell(r['qa'], bold=True)} "
                 f"\\ \\textcolor{{green!60!black}}{{({delta(r['qa'], r['bleu'])})}} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def render_opusparcus_bins_text(rows: List[Dict]) -> str:
    """rows: {lang, qa_bins, bleu_bins} where *_bins have Q1..Q4 + Q4_minus_Q1."""
    L = ["=" * 96,
         "OPUS-PARCUS: mean metric score across human quality bins (Q1 bad .. Q4 good)",
         "=" * 96,
         f"  {'Lang':<6}{'Metric':<7}{'Q1':>8}{'Q2':>8}{'Q3':>8}{'Q4':>8}{'Q4-Q1':>9}"]
    for r in rows:
        for name, key in (("QA", "qa_bins"), ("BLEU", "bleu_bins")):
            bn = r[key]
            def g(k):
                return "n/a" if bn.get(k) is None else f"{bn[k]:.1f}"
            L.append(f"  {r['lang']:<6}{name:<7}{g('Q1'):>8}{g('Q2'):>8}{g('Q3'):>8}"
                     f"{g('Q4'):>8}{g('Q4_minus_Q1'):>9}")
        L.append("-" * 96)
    return "\n".join(L)


def render_opusparcus_bins_latex(rows: List[Dict]) -> str:
    L = [r"\begin{table}[!h]", r"\centering",
         r"\caption{Mean metric scores across human quality bins. "
         r"Quality bins are defined by human annotation scores: "
         r"Q1 = 1--1.5 (bad), Q2 = 2--2.5, Q3 = 3--3.5, and Q4 = 4 (good). "
         r"QA scores are reported in percentages and BLEU-4 scores in points. "
         r"The Q4--Q1 separation for QA is highlighted in green.}",
         r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"\textbf{Lang.} & \textbf{Metric} & \textbf{Q1 (bad)} & \textbf{Q2 (quite bad)} & "
         r"\textbf{Q3 (quite good)} & \textbf{Q4 (good)} & \textbf{Q4--Q1} \\", r"\midrule"]

    def g(bn, k):
        return "n/a" if bn.get(k) is None else f"{bn[k]:.1f}"

    def sep(bn):
        v = bn.get("Q4_minus_Q1")
        return "n/a" if v is None else f"{v:+.1f}"

    for i, r in enumerate(rows):
        q, b = r["qa_bins"], r["bleu_bins"]
        L.append(f"{r['lang']} & QA   & {g(q,'Q1')} & {g(q,'Q2')} & {g(q,'Q3')} & {g(q,'Q4')} & "
                 f"\\textbf{{\\textcolor{{green!60!black}}{{{sep(q)}}}}} \\\\")
        L.append(f"   & BLEU & {g(b,'Q1')} & {g(b,'Q2')} & {g(b,'Q3')} & {g(b,'Q4')} & {sep(b)} \\\\")
        if i < len(rows) - 1:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# PAWS-X meaning-flip table (input word-perturbation discrimination)
# ---------------------------------------------------------------------------

def render_pawsx_flip_text(rows: List[Dict]) -> str:
    """rows: {lang, n, n_para, n_flip, auc_bleu, auc_qa, bleu_para, bleu_flip,
    qa_para, qa_flip} (BLEU means on 0-100, QA means in %). AUC = P(paraphrase >
    flipped); 0.5 = blind, 1.0 = perfect meaning-flip detector."""
    L = ["=" * 104,
         "PAWS-X MEANING-FLIP: ROC-AUC (P[paraphrase > flipped]); higher = better meaning sensitivity",
         "=" * 104,
         f"  {'Lang':<6}{'n':>7}{'AUC-BLEU':>10}{'AUC-QA':>9}{'Δ':>7}   "
         f"{'BLEU para/flip':<18}{'QA% para/flip':<16}"]
    for r in rows:
        def f(x, nd=2):
            return "n/a" if x is None else f"{x:.{nd}f}"
        d = (r["auc_qa"] - r["auc_bleu"]) if (r["auc_qa"] is not None and r["auc_bleu"] is not None) else None
        dcell = "" if d is None else f"{d:+.3f}"
        bleu_cell = f"{f(r['bleu_para'])}/{f(r['bleu_flip'])}"
        qa_cell = f"{f(r['qa_para'], 1)}/{f(r['qa_flip'], 1)}"
        L.append(f"  {r['lang']:<6}{r['n']:>7}{f(r['auc_bleu'], 3):>10}{f(r['auc_qa'], 3):>9}"
                 f"{dcell:>7}   {bleu_cell:<18}{qa_cell:<16}")
    L.append("-" * 104)
    aucs_qa = [r["auc_qa"] for r in rows if r["auc_qa"] is not None]
    aucs_bl = [r["auc_bleu"] for r in rows if r["auc_bleu"] is not None]
    if aucs_qa and aucs_bl:
        wins = sum(1 for r in rows if r["auc_qa"] is not None and r["auc_bleu"] is not None
                   and r["auc_qa"] > r["auc_bleu"])
        L.append(f"  mean AUC: QA {sum(aucs_qa)/len(aucs_qa):.3f}  vs  BLEU "
                 f"{sum(aucs_bl)/len(aucs_bl):.3f}   (QA wins {wins}/{len(rows)} languages)")
    return "\n".join(L)


def render_pawsx_flip_latex(rows: List[Dict]) -> str:
    L = [r"\begin{table}[!h]", r"\centering",
         r"\caption{PAWS-X meaning-flip discrimination. ROC-AUC = probability a metric "
         r"scores a true paraphrase above a meaning-flipped pair (surface overlap held high "
         r"in both classes). QA improvement over BLEU shown in green.}",
         r"\label{tab:pawsx_flip}",
         r"\begin{tabular}{lrrrr}", r"\toprule",
         r"\textbf{Lang.} & $n$ & \textbf{BLEU AUC} & \textbf{QA AUC} & \textbf{$\Delta$} \\",
         r"\midrule"]
    for r in rows:
        def f(x, nd=3):
            return "n/a" if x is None else f"{x:.{nd}f}"
        if r["auc_qa"] is not None and r["auc_bleu"] is not None:
            d = r["auc_qa"] - r["auc_bleu"]
            delta = f"\\textcolor{{green!60!black}}{{{d:+.3f}}}"
        else:
            delta = "n/a"
        L.append(f"{r['lang']} & {r['n']:,} & {f(r['auc_bleu'])} & "
                 f"\\textbf{{{f(r['auc_qa'])}}} & {delta} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# SLT input-ablation: QA vs BLEU-4 sensitivity to input distortions
# ---------------------------------------------------------------------------

def render_ablation_qa_bleu_text(model_label: str, rows: List[Dict], floor: Dict = None) -> str:
    """rows (ordered, baseline first): {condition, n, bleu4, qa (%), bleu_ret, qa_ret,
    and (when a floor is available) bleu_ret_fc, qa_ret_fc, grounding_qa, grounding_bleu}.
    Retention = metric(condition)/metric(baseline)*100. ret* = floor-corrected
    (metric-floor)/(baseline-floor). Grounding G = 1 - ret* on QA (content): the
    fraction of the model's input-contributed content the distortion ablates."""
    L = ["=" * 104,
         f"QA vs BLEU-4 sensitivity + grounding: {model_label}",
         "(ret = % of baseline kept; ret* = floor-corrected; G_qa = 1-ret*(QA) = content grounding in that signal)"]
    if floor:
        L.append(f"floor (input-destroyed / mismatched passage): QA={floor.get('qa')}%  BLEU={floor.get('bleu')}")
    L += ["=" * 104,
          f"  {'condition':<24}{'n':>5}{'BLEU-4':>8}{'QA%':>7}{'Bret%':>7}{'Qret%':>7}"
          f"{'Bret*%':>8}{'Qret*%':>8}{'G_qa':>7}{'G_bleu':>8}"]
    for r in rows:
        def f(x, nd=1):
            return "n/a" if x is None else f"{x:.{nd}f}"
        L.append(f"  {r['condition']:<24}{r['n']:>5}{f(r['bleu4'],2):>8}{f(r['qa']):>7}"
                 f"{f(r.get('bleu_ret')):>7}{f(r.get('qa_ret')):>7}"
                 f"{f(r.get('bleu_ret_fc')):>8}{f(r.get('qa_ret_fc')):>8}"
                 f"{f(r.get('grounding_qa'),2):>7}{f(r.get('grounding_bleu'),2):>8}")
    L.append("-" * 104)
    dist = [r for r in rows if r["condition"] != "baseline"
            and r.get("qa_ret") is not None and r.get("bleu_ret") is not None]
    if dist:
        mqa = sum(r["qa_ret"] for r in dist) / len(dist)
        mbl = sum(r["bleu_ret"] for r in dist) / len(dist)
        L.append(f"  mean retention over {len(dist)} distortions: QA {mqa:.1f}%  vs  BLEU {mbl:.1f}%")
    gq = [r for r in dist if r.get("grounding_qa") is not None]
    if gq:
        mg = sum(r["grounding_qa"] for r in gq) / len(gq)
        L.append(f"  mean content-grounding G_qa over {len(gq)} distortions: {mg:.2f}  "
                 f"(0 = model ignores the signal for content, 1 = fully relies on it)")
    L.append("=" * 104)
    return "\n".join(L)


def render_ablation_qa_bleu_latex(model_label: str, rows: List[Dict], floor: Dict = None) -> str:
    fl = (f" Floor QA={floor.get('qa')}\\%, BLEU={floor.get('bleu')}." if floor else "")
    L = [r"\begin{table}[!h]", r"\centering",
         rf"\caption{{QA vs BLEU-4 sensitivity and content-grounding ({model_label})."
         r" ret = metric as \% of the model's baseline; ret$^*$ = floor-corrected; "
         r"$G_{qa}=1-\text{ret}^*_{qa}$ is the fraction of the model's input-contributed "
         rf"content the distortion ablates.{fl}}}",
         r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"\textbf{Condition} & $n$ & \textbf{BLEU} & \textbf{QA\%} & "
         r"\textbf{B ret$^*$} & \textbf{Q ret$^*$} & $G_{qa}$ & $G_{bleu}$ \\", r"\midrule"]
    for r in rows:
        def f(x, nd=1):
            return "n/a" if x is None else f"{x:.{nd}f}"
        L.append(f"{r['condition'].replace('_',' ')} & {r['n']} & {f(r['bleu4'],2)} & {f(r['qa'])} & "
                 f"{f(r.get('bleu_ret_fc'))} & {f(r.get('qa_ret_fc'))} & "
                 f"{f(r.get('grounding_qa'),2)} & {f(r.get('grounding_bleu'),2)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# WMT metric-behaviour study: BLEU-4 vs QA agreement and the MQM decomposition
# ---------------------------------------------------------------------------

def _c(v, nd=3) -> str:
    return "   -  " if v is None else f"{v:>{3+nd}.{nd}f}"


def render_agreement_history_text(rows: List[Dict]) -> str:
    """BLEU-4 vs QA agreement per test set, chronological, with the era break marked.

    No human judgments are involved: these are correlations BETWEEN the two metrics.
    Where they agree, surface overlap is proxying content; where they diverge, BLEU is
    responding to something the QA metric does not count as content."""
    rows = sorted(rows, key=lambda r: (r["year"], r["pair"], r["key"]))
    L = ["=" * 126,
         "BLEU-4 vs QA AGREEMENT: WMT 2011-2024 (metric-vs-metric; NO human labels)",
         "=" * 126,
         "seg = over all (system x segment) instances. sys = over per-system means "
         "(small n, noisy per set).",
         "pair% = per-segment pairwise ranking agreement, ties excluded (tie% shown). "
         "sysSD = spread across",
         "systems = how much room each metric has to rank at all (low = saturated).",
         "",
         "QA outcomes split three ways (they sum to 100): pres% = fact preserved "
         "(the QA score itself);",
         "absent% = the LLM answered 'not stated', i.e. the fact was DROPPED -> an "
         "omission signal;",
         "wrong% = the LLM picked a different content option, i.e. the fact was "
         "CHANGED -> a substitution signal.",
         "The 'clean' columns repeat seg tau / pair% over artefact-free systems only "
         "(lowercased or still-",
         "tokenised submissions are flagged, never dropped; 'fl' counts them).",
         "",
         f"{'test set':18s}{'yr':>5}{'era':>8}{'segs':>6}{'sys':>4}{'fl':>3}{'inst':>7}"
         f"{'BLEU':>7}{'pres%':>7}{'absent%':>8}{'wrong%':>7}"
         f"{'seg rho':>8}{'seg tau':>8}{'sys tau':>8}{'pair%':>7}{'tie%':>6}"
         f"{'|clean tau':>11}{'pair%':>7}",
         "-" * 126]
    prev_era = None
    for r in rows:
        if prev_era is not None and r["era"] != prev_era:
            L.append("-" * 126 + "   <- era break: archive (all systems, no labels) "
                                 "| MQM (rated subset, typed labels)")
        prev_era = r["era"]
        seg, sysc, pw = r["segment"], r["system"], r["pairwise"]
        oc = r.get("outcomes") or {}
        cl = r.get("clean") or {}
        n_fl = len(r.get("artefacts") or {})
        ct = _c((cl.get("segment") or {}).get("kendall")) if cl.get("segment") else "     -"
        cp = ((cl.get("pairwise") or {}).get("agreement")
              if cl.get("pairwise") else None)
        cps = f"{cp*100:>7.1f}" if cp is not None else "      -"
        pct = lambda v: "     - " if v is None else f"{v*100:7.1f}"  # noqa: E731
        L.append(
            f"{r['key']:18s}{r['year']:>5}{r['era']:>8}{r['n_segments']:>6}"
            f"{r['n_systems']:>4}{n_fl:>3}{r['n_instances']:>7}"
            f"{r['mean_bleu4']:>7.2f}{pct(oc.get('preserved')):>7}"
            f"{pct(oc.get('absent')):>8}{pct(oc.get('wrong')):>7}"
            f"{_c(seg.get('spearman')):>8}"
            f"{_c(seg.get('kendall')):>8}{_c(sysc.get('kendall')):>8}"
            f"{(pw['agreement']*100 if pw['agreement'] is not None else float('nan')):>7.1f}"
            f"{(pw['tie_rate']*100 if pw['tie_rate'] is not None else float('nan')):>6.1f}"
            f"{ct:>11}{cps:>7}")
    L.append("-" * 126)
    taus = [r["segment"].get("kendall") for r in rows
            if r["segment"].get("kendall") is not None]
    if taus:
        L.append(f"  segment-level BLEU-QA agreement spans tau {min(taus):+.3f} .. "
                 f"{max(taus):+.3f} over {len(taus)} test sets")
    absents = [(r.get("outcomes") or {}).get("absent_share_of_failures") for r in rows]
    absents = [a for a in absents if a is not None]
    if absents:
        L.append(f"  of all QA failures, {statistics.mean(absents)*100:.0f}% on average "
                 f"are ABSENT (content dropped) rather than WRONG (content changed)")
    L.append("  NOTE the two eras are different kinds of sample: pre-2020 covers ALL "
             "submitted systems,")
    L.append("  2020+ only the MQM-rated subset. Compare within an era before comparing "
             "across the break.")
    L.append("=" * 126)
    return "\n".join(L)


def render_agreement_history_latex(rows: List[Dict]) -> str:
    rows = sorted(rows, key=lambda r: (r["year"], r["pair"], r["key"]))
    L = [r"\begin{table*}[!t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
         r"Test set & Era & $n_{\mathrm{sys}}$ & BLEU-4 & Pres.\% & Abs.\% & "
         r"Wrong\% & $\rho_{\mathrm{seg}}$ & $\tau_{\mathrm{seg}}$ & "
         r"$\tau_{\mathrm{sys}}$ & Pair.\% \\", r"\midrule"]
    for r in rows:
        seg, sysc, pw = r["segment"], r["system"], r["pairwise"]
        oc = r.get("outcomes") or {}
        f = lambda v, nd=3: "--" if v is None else f"{v:.{nd}f}"  # noqa: E731
        pc = lambda v: "--" if v is None else f"{v*100:.1f}"      # noqa: E731
        L.append(f"{r['key'].replace('_', '-')} & {r['era']} & {r['n_systems']} & "
                 f"{r['mean_bleu4']:.2f} & {pc(oc.get('preserved'))} & "
                 f"{pc(oc.get('absent'))} & {pc(oc.get('wrong'))} & "
                 f"{f(seg.get('spearman'))} & {f(seg.get('kendall'))} & "
                 f"{f(sysc.get('kendall'))} & "
                 f"{f(pw['agreement'] and pw['agreement']*100, 1)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Agreement between BLEU-4 and the QA content metric across WMT "
          r"2011--2024. No human judgements are used: all statistics are between the "
          r"two metrics, computed on identical instances from a shared question bank. "
          r"$\tau_{\mathrm{sys}}$ is over per-system means and is small-$n$. "
          r"Pair.\% is per-segment pairwise ranking agreement with ties excluded. "
          r"The \emph{archive} era covers all submitted systems; the \emph{mqm} era "
          r"only the MQM-rated subset. QA outcomes are question-micro-averaged and sum "
          r"to 100: \emph{Pres.} = fact preserved, \emph{Abs.} = the LLM answered "
          r"`not stated' (content dropped), \emph{Wrong} = a different content option "
          r"(content changed).}",
          r"\end{table*}"]
    return "\n".join(L)


def render_decomposition_text(rows: List[Dict]) -> str:
    """The three decomposition views, most load-bearing first."""
    rows = sorted(rows, key=lambda r: (r["year"], r["pair"]))
    L = ["=" * 118,
         "MQM ERROR DECOMPOSITION: what does each metric actually track? (2020-2024)",
         "=" * 118,
         "Spearman rho against MQM error SEVERITY (|score|, larger = worse); metric",
         "columns are error magnitudes (bleu_err = 100-BLEU, qa_err = 1-QA), so a",
         "POSITIVE rho always means the metric agrees with the human annotators.",
         "MT systems only; human refs excluded from the grids, retained in view 3.",
         ""]

    L.append("VIEW 1: THE 2x2 DIAGONAL (segment level)")
    L.append("  QA's ABSENT rate should track human OMISSION; its WRONG rate should")
    L.append("  track human MISTRANSLATION -- each more strongly than the other.")
    L.append(f"  {'dataset':14s}{'n':>7}{'abs~omis':>10}{'abs~mist':>10}"
             f"{'wr~mist':>10}{'wr~omis':>10}{'diag':>7}")
    L.append("  " + "-" * 68)
    holds = 0
    tested = 0
    for r in rows:
        d = r.get("diagonal_segment") or {}
        if d.get("diagonal_holds") is not None:
            tested += 1
            holds += bool(d["diagonal_holds"])
        L.append(f"  {r['key']:14s}{d.get('n', 0):>7}"
                 f"{_f3(d.get('absent_vs_omission')):>10}"
                 f"{_f3(d.get('absent_vs_mistranslation')):>10}"
                 f"{_f3(d.get('wrong_vs_mistranslation')):>10}"
                 f"{_f3(d.get('wrong_vs_omission')):>10}"
                 f"{str(d.get('diagonal_holds')):>7}")
    L.append("  " + "-" * 68)
    if tested:
        L.append(f"  diagonal holds in {holds}/{tested} datasets")
    L.append("")

    L.append("VIEW 2: CONTENT vs SURFACE DISSOCIATION (segment level, robust n)")
    L.append(f"  {'dataset':14s}{'n':>7} | {'QA_err vs':>12}{'content':>9}{'surface':>9}"
             f" | {'BLEU_err vs':>13}{'content':>9}{'surface':>9} | verdict")
    L.append("  " + "-" * 96)
    qa_wins = bleu_wins = 0
    for r in rows:
        g = r.get("segment") or {}
        q, b = g.get("qa_err") or {}, g.get("bleu_err") or {}
        qc, qs = (q.get("content") or {}).get("spearman"), (q.get("surface") or {}).get("spearman")
        bc, bs = (b.get("content") or {}).get("spearman"), (b.get("surface") or {}).get("spearman")
        verdict = ""
        if None not in (qc, bc, qs, bs):
            if qc > bc:
                qa_wins += 1
            if bs > qs:
                bleu_wins += 1
            verdict = ("QA>BLEU on content" if qc > bc else "BLEU>QA on content")
            verdict += ", " + ("BLEU>QA on surface" if bs > qs else "QA>BLEU on surface")
        L.append(f"  {r['key']:14s}{r.get('n_instances_grid', 0):>7} | "
                 f"{'':12}{_f3(qc):>9}{_f3(qs):>9} | {'':13}{_f3(bc):>9}{_f3(bs):>9} | {verdict}")
    L.append("  " + "-" * 96)
    L.append(f"  QA beats BLEU on CONTENT in {qa_wins}/{len(rows)} datasets; "
             f"BLEU beats QA on SURFACE in {bleu_wins}/{len(rows)}")
    L.append("")

    L.append("VIEW 3: MT vs HUMAN REFERENCE (the reference-divergence pathology)")
    L.append("  Expert MQM rates the human references BEST (lowest severity). Does each")
    L.append("  metric agree? BLEU frequently does not.")
    L.append(f"  {'dataset':14s}{'group':11s}{'n_sys':>6}{'MQM sev':>9}{'BLEU-4':>8}"
             f"{'QA%':>7}{'absent%':>9}{'wrong%':>8}")
    L.append("  " + "-" * 74)
    inverted = 0
    checked = 0
    for r in rows:
        gm = r.get("group_means") or {}
        mt, hr = gm.get("mt"), gm.get("human_ref")
        for label, g in (("MT", mt), ("human ref", hr)):
            if not g:
                continue
            L.append(f"  {r['key'] if label == 'MT' else '':14s}{label:11s}"
                     f"{g['n_systems']:>6}{g['mqm_total']:>9.3f}{g['bleu4']:>8.2f}"
                     f"{g['qa']*100:>7.1f}{g['absent']*100:>9.1f}{g['wrong']*100:>8.1f}")
        if mt and hr:
            checked += 1
            # MQM says refs are better (lower severity); does BLEU say the opposite?
            if hr["mqm_total"] < mt["mqm_total"] and hr["bleu4"] < mt["bleu4"]:
                inverted += 1
                L.append(f"  {'':14s}-> BLEU INVERTS: refs better by MQM "
                         f"({hr['mqm_total']:.2f} vs {mt['mqm_total']:.2f}) but LOWER BLEU "
                         f"({hr['bleu4']:.2f} vs {mt['bleu4']:.2f}); "
                         f"QA {hr['qa']*100:.1f} vs {mt['qa']*100:.1f}")
    L.append("  " + "-" * 74)
    if checked:
        L.append(f"  BLEU contradicts MQM about MT-vs-human in {inverted}/{checked} "
                 f"datasets with rated human references")
    L.append("")
    L.append("CAVEATS: total-MQM correlations are NOT headlined (total MQM is dominated")
    L.append("by fluency/style mass, so it tests neither claim). System-level grids in")
    L.append("results.json are small-n (7-19 systems, SE ~ +-0.25 on tau) -- indicative only.")
    L.append("=" * 118)
    return "\n".join(L)


def _f3(v) -> str:
    return "   -  " if v is None else f"{v:+.3f}"


def render_decomposition_latex(rows: List[Dict]) -> str:
    rows = sorted(rows, key=lambda r: (r["year"], r["pair"]))
    L = [r"\begin{table*}[!t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r"& & \multicolumn{3}{c}{QA (as error rate)} & \multicolumn{3}{c}{BLEU-4 (as error rate)} & \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Dataset & $n$ & Content & Surface & Mistr. & Content & Surface & Mistr. & Diag. \\",
         r"\midrule"]
    for r in rows:
        g = r.get("segment") or {}
        q, b = g.get("qa_err") or {}, g.get("bleu_err") or {}
        d = r.get("diagonal_segment") or {}
        L.append(f"{r['key'].replace('_', '-')} & {r.get('n_instances_grid', 0)} & "
                 f"{_f3((q.get('content') or {}).get('spearman'))} & "
                 f"{_f3((q.get('surface') or {}).get('spearman'))} & "
                 f"{_f3((q.get('mistranslation') or {}).get('spearman'))} & "
                 f"{_f3((b.get('content') or {}).get('spearman'))} & "
                 f"{_f3((b.get('surface') or {}).get('spearman'))} & "
                 f"{_f3((b.get('mistranslation') or {}).get('spearman'))} & "
                 f"{'yes' if d.get('diagonal_holds') else 'no'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Spearman correlation of each metric with MQM error-type severity, "
          r"segment level, MT systems only. Both metrics are oriented as error "
          r"magnitudes so a positive value means agreement with the human annotators. "
          r"\emph{Diag.} reports whether the predicted 2$\times$2 diagonal holds: QA's "
          r"\emph{absent} rate tracking human \emph{omission} and its \emph{wrong} rate "
          r"tracking \emph{mistranslation}, each above the mismatched pairing. "
          r"Correlations against total MQM are kept in results.json but not tabulated: "
          r"total MQM is dominated by fluency and style mass and tests neither claim.}",
          r"\end{table*}"]
    return "\n".join(L)

