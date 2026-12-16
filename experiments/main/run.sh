#!/usr/bin/env bash
# Main paper, Sections 3-6, in paper order.
#   Sec. 3  Preliminaries: Correlations and Attributions of BLEU-4 in SLT
#             Fig. input_modification   BLEU-4 retention under input corruption
#   Sec. 4  Implications for SLT Evaluation
#             Fig. bleuretention        gloss/text POS distributions + BLEU-4 attribution
#             Fig. structdiff           coverage vs ordering, what survives corruption
#   Sec. 5  Measuring Content Preservation
#             Tab. questiongeneration   question yield and content coverage
#             Tab. validation           invariance SNR, OpusParcus rho, PAWS-X AUC
#             Fig. oprank, Fig. opsim   OpusParcus graded paraphrase quality
#             Fig. wmt                  Kendall concordance with human judgements, 2011-2024
#   Sec. 6  QA-based Evaluation for SLT
#             Tab. cost, Tab. stability   pipeline cost and run-to-run stability
#             Fig. sensitivity            exposure to training-likeness
#             Tab. combined_results       reported vs reproduced BLEU-1/BLEU-4 + QA, and ranks
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
R=results/main

# ---- Shared inputs (--rerun only) ---------------------------------------------
# Decoded predictions feed Fig. input_modification and Tab. combined_results; the bank
# written by the QA scoring feeds Tab. questiongeneration. Both are produced first.

step "Decode every (model, dataset, condition)  [GPU, the long one]"
# The masking conditions need segmentation masks under SLT_SEG_ROOT, which are not
# distributed; the decoder stops with instructions if they are missing.
if need gpu; then
  $PY_SLT src/experiments/slt/ablation_predictions.py --skip-existing
else skip "predictions are not released; the results that score them are tracked"; fi

step "BLEU-1, BLEU-4 and BLEU-4 CI of the baselines (Tab. combined_results)  [cheap, needs predictions]"
if need gpu; then $PY src/experiments/slt/score_predictions.py
else skip "tracked: $R/ablation_bleu_scores/"; fi

step "QA-score the decoded predictions  [LLM]"
if need llm; then
  $PY src/experiments/slt/ablation_qa_vs_bleu.py --dataset phoenix
  $PY src/experiments/slt/ablation_qa_vs_bleu.py --dataset csl \
      --out-dir results/main/ablation_qa_vs_bleu_csl
else skip "tracked: results/main/ablation_qa_vs_bleu{,_csl}/qwen2.5-32b/tables.txt"; fi

# ---- Sec. 3 --------------------------------------------------------------------

step "Fig. input_modification  [cheap]"
$PY src/experiments/slt/ablation_retention_heatmap.py --columns baseline mask_hands mask_face mask_face_hands temporal_shuffle_frames gaussian_noise
cp "$R/ablation_retention_heatmap/ablation_heatmap_merged_retention_main.png" \
   "$R/ablation_retention_heatmap/retention_main_SEGMENTATION.png"

# ---- Sec. 4 --------------------------------------------------------------------

step "POS-resolved recall + 4-gram precision, per dataset  [spaCy]"
if need spacy; then
  $PY src/experiments/slt/ablation_loss_vs_reshuffle.py
  $PY src/experiments/slt/ablation_loss_vs_reshuffle.py --dataset csl
else skip "needs the spaCy transformer pipelines"; fi

step "POS distributions + BLEU-4 attribution (Fig. bleuretention inputs)  [spaCy, needs predictions]"
# Regenerates results/main/pos_bleu_attribution/. The Phoenix gloss row is reproduced
# approximately (see the script header); every other value as in the paper.
if need spacy; then
  $PY src/experiments/slt/build_pos_bleu_attribution.py --dataset phoenix
  $PY src/experiments/slt/build_pos_bleu_attribution.py --dataset csl
else skip "tracked: $R/pos_bleu_attribution/"; fi

step "QA content/function attribution (bars under Figs. qaretheat, maskvariantsretentions)  [spaCy]"
if need spacy; then
  $PY src/experiments/slt/metric_attribution.py
  $PY src/experiments/slt/metric_attribution.py --dataset csl
else skip "needs the spaCy transformer pipelines"; fi

step "Fig. bleuretention  [cheap]"
$PY src/experiments/slt/combined_attribution.py
$PY src/experiments/slt/combined_attribution.py --dataset csl

step "Fig. structdiff  [cheap]"
$PY src/experiments/slt/combined_loss_vs_reshuffle.py

# ---- Sec. 5 --------------------------------------------------------------------

step "Question yield and content coverage (Tab. questiongeneration)  [spaCy]"
# Coverage needs the reference text, so it reads the bank the QA scoring above writes
# (the released data/qa_banks copy carries only ref_sha256).
BANK=$R/ablation_qa_vs_bleu/qwen2.5-32b/questions.jsonl
BANK_CSL=$R/ablation_qa_vs_bleu_csl/qwen2.5-32b/questions.jsonl
if need spacy && [ -f "$BANK" ] && [ -f "$BANK_CSL" ]; then
  $PY src/experiments/qa/qa_content_coverage.py \
      --bank "PHOENIX14T:de:$BANK" --bank "CSL-Daily:zh:$BANK_CSL"
  # The signed rows (mean and SD over the ten stability banks) are computed in Sec. 6,
  # after the stability repeats that write those banks.
elif need spacy; then skip "needs $BANK and $BANK_CSL, written by the QA scoring step"
else skip "needs the spaCy transformer pipelines; tracked: $R/qa_content_coverage/, results/appendix/qa_content_coverage_stability/"; fi

step "Paraphrase invariance (Tab. validation SNR rows)"
if need llm; then $PY src/experiments/qa/paraphrase_invariance.py
else                  $PY src/experiments/qa/paraphrase_invariance.py --report-only; fi

step "OpusParcus graded quality (Tab. validation, Figs. oprank + opsim)"
if need llm; then $PY src/experiments/qa/opusparcus_quality.py
else                  $PY src/experiments/qa/opusparcus_quality.py --report-only; fi
$PY src/visualization/paraphrase_quality_ranks.py --model qwen2.5-32b       # Fig. oprank
$PY src/visualization/paraphrase_quality_alignment.py --model qwen2.5-32b   # Fig. opsim

step "PAWS-X meaning flip (Tab. validation AUC row; also Tab. pawsx_flip in the appendix)"
if need llm; then $PY src/data/fetch/fetch_paws.py                       # PAWS is not redistributed
                      $PY src/experiments/qa/pawsx_meaning_flip.py
else                  $PY src/experiments/qa/pawsx_meaning_flip.py --report-only; fi

step "WMT metric-agreement history + MQM decomposition (Fig. wmt inputs)  [LLM, hours]"
if need llm; then
  FRESH=1 SEGMENTS=250 MAX_SYSTEMS=0 bash experiments/qa/run_metric_study.sh
else skip "tracked: $R/metric_agreement_history, $R/mqm_error_decomposition"; fi

step "Fig. wmt  [cheap]"
# The concordance itself needs the 298 MB WMT preference dump and the untracked MQM
# decomposition, so retrieve mode plots from the tracked human_concordance results.
if need llm; then $PY src/experiments/qa/human_concordance.py --model qwen2.5-32b
else skip "needs the WMT preference dump and the MQM decomposition; plotting from tracked $R/human_concordance"; fi
$PY src/visualization/human_concordance_lowbleu.py --model qwen2.5-32b

# ---- Sec. 6 --------------------------------------------------------------------

step "Ten end-to-end stability repeats  [LLM, ~13 h]"
if need llm; then
  MAX_HOURS=24 bash src/experiments/slt/qa_stability_runs.sh
else skip "the ten published repeats are tracked under $R/qa_stability"; fi

step "Tab. cost + Tab. stability  [cheap]"
# Tab. cost is read from the repeats' run logs, which are not tracked.
if [ -d "$R/qa_stability/logs" ]; then $PY src/experiments/slt/qa_cost_report.py --root $R/qa_stability
else printf '    tracked: %s\n' "$R/qa_stability/cost_table.txt"; fi
$PY src/experiments/slt/qa_stability_report.py --root $R/qa_stability

step "Per-stage identical-output rates across the repeats (Appendix, run-to-run stability)  [cheap, needs the repeats' caches]"
# Reads the repeats' LLM caches, which are not released (they quote the references).
if need llm; then $PY src/experiments/slt/qa_stability_identity.py --root $R/qa_stability
else skip "tracked: $R/qa_stability/identity.txt"; fi

step "Tab. questiongeneration, signed rows: coverage over the ten stability banks  [spaCy]"
# Reads the repeats' questions.jsonl (reference text included), which only a --rerun of
# the stability repeats above writes; the tracked copies carry only ref_sha256.
if need spacy; then $PY src/experiments/qa/qa_coverage_stability.py
else skip "needs the stability repeats' banks; tracked: results/appendix/qa_content_coverage_stability/"; fi

step "Training-likeness: per-reference likeness, binned and windowed metric trends  [minutes]"
if need llm; then
  $PY src/experiments/overfitting/training_likeness_trends.py
else skip "the training-likeness CSVs are tracked under $R/overfitting"; fi

step "Fig. sensitivity  [cheap]"
$PY src/visualization/overfitting_onecol.py --view sensitivity

step "Tab. combined_results"
printf '    from the QA scoring step: %s\n' "$R/ablation_qa_vs_bleu{,_csl}/qwen2.5-32b/tables.txt"
$PY src/experiments/slt/qa_confidence_intervals.py     # the QA column's 95% intervals

printf '\n-> %s\n' "$R/README.md  (where each figure and table lives)"
