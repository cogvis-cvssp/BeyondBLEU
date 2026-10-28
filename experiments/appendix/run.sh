#!/usr/bin/env bash
# Supplementary material, in paper order. --rerun reads the decoded predictions and QA
# results that experiments/main/run.sh --rerun produces, so run that first.
#   Input Corruption: Protocol and Retention
#     Fig. maskvariants             the two mask variants on one frame each
#     Fig. maskvariantsretentions   BLEU-4 and QA retention, bounding-box masks
#     Fig. qaretheat                QA retention, segmentation masks
#   Content and Function Words: Tagging, Distribution and Attribution
#     Fig. wordfreq_*               content/function word distributions
#   Human Evaluation of QA-based pipeline
#     Tab. human_eval, human_answer
#   Per-language Question Yield and Content Coverage
#     Tab. qayield, qaposcov
#   Per-language Validation Results
#     Tab. pawsx_flip               per-language meaning inversion
#   Run-to-Run Stability: Sources and Per-System Numbers
#     Fig. qastability              QA accuracy per repeat
#     Fig. performancedist          per-instance BLEU-4 and QA distributions
#   Training-Likeness: Exclusions and Cumulative View
#     Fig. retained                 training-likeness, retained-only view
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
R=results/appendix
COLS_SEG="baseline mask_hands mask_face mask_face_hands temporal_shuffle_frames gaussian_noise"
COLS_BOX="baseline mask_hands_bbox mask_face_bbox mask_face_hands_bbox temporal_shuffle_frames gaussian_noise"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# ---- Input Corruption ------------------------------------------------------------

step "Fig. maskvariants  [SLT env, CPU]"
if need gpu; then $PY_SLT src/experiments/slt/mask_variant_figure.py
else skip "needs one decoded frame from the SLT env (PY_SLT)"; fi

step "Fig. qaretheat  [cheap]"
# The paper's QA retentions come from the tracked corruption sweep (qwen2.5-32b-corruption,
# bank released beside it), generated and answered by an earlier version of the QA
# pipeline (n_questions=10, gen_mode "extract" in its results.json meta) that no longer
# ships, so re-answering that bank with the current code does not reproduce it exactly.
# Both modes plot that sweep. The main driver's --rerun scores every condition on a
# fresh bank under qwen2.5-32b/; plot that with --teacher qwen2.5-32b.
[ "$MODE" = rerun ] && printf '    note: plotting the tracked corruption sweep; --teacher qwen2.5-32b plots the fresh rerun\n'
$PY src/experiments/slt/ablation_qa_retention_heatmap.py --teacher qwen2.5-32b-corruption --columns $COLS_SEG
cp "$R/ablation_qa_retention_heatmap/ablation_heatmap_merged_qa_retention_main.png" \
   "$R/ablation_qa_retention_heatmap/qa_retention_main_SEGMENTATION.png"

step "Fig. maskvariantsretentions  [cheap]"
# Rendered into a scratch directory, so the segmentation-mask intermediates the main
# figure and Fig. qaretheat share are left as they are.
$PY src/experiments/slt/ablation_retention_heatmap.py --columns $COLS_BOX --out-dir "$TMP/bleu"
cp "$TMP/bleu/ablation_heatmap_merged_retention_main.png" \
   results/main/ablation_retention_heatmap/retention_main_BBOX.png
$PY src/experiments/slt/ablation_qa_retention_heatmap.py --teacher qwen2.5-32b-corruption --columns $COLS_BOX --out-dir "$TMP/qa"
cp "$TMP/qa/ablation_heatmap_merged_qa_retention_main.png" \
   "$R/ablation_qa_retention_heatmap/qa_retention_main_BBOX.png"

# ---- Content and Function Words --------------------------------------------------

step "Figs. wordfreq_*  [spaCy]"
if need spacy; then $PY src/experiments/slt/word_frequency_distribution.py
else skip "tracked: $R/word_frequency/"; fi

# ---- Human Evaluation ------------------------------------------------------------

step "Tab. human_eval + Tab. human_answer  [cheap]"
# The packs and annotations are not released; only the two tables are tracked.
if compgen -G "evaluation/human_eval/packs/*/pack.json" > /dev/null; then
  $PY src/experiments/human_eval/human_eval_table.py --max-spans 100 --max-items 50
  $PY src/experiments/human_eval/answer_table.py
else printf '    annotations not released; tracked: %s\n' "$R/human_eval/tables/{human_eval.txt,answer_quality.tex}"; fi

# ---- Per-language Question Yield and Content Coverage ----------------------------

step "Tab. qayield + Tab. qaposcov"
printf '    tracked: %s\n' "$R/qa_content_coverage_{spoken,stability}/table.txt, results/main/qa_content_coverage/table.txt (per-POS rows: the coverage.json files beside them)"

# ---- Per-language Validation Results ---------------------------------------------

step "Tab. pawsx_flip"
printf '    from the main driver'"'"'s PAWS-X step: %s\n' "results/main/pawsx_meaning_flip/qwen2.5-32b/table.txt"

# ---- Run-to-Run Stability --------------------------------------------------------

step "Fig. qastability  [cheap]"
$PY src/visualization/qa_stability.py

step "Fig. performancedist  [cheap]"
$PY src/experiments/overfitting/qa_distribution.py

# ---- Training-Likeness -----------------------------------------------------------

step "Fig. retained  [cheap]"
$PY src/visualization/overfitting_onecol.py --view retained

printf '\n-> %s\n' "$R/README.md  (where each figure and table lives)"
