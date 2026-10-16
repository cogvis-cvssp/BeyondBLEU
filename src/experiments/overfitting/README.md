# Training-likeness

How much of a metric's score follows from a reference resembling the training targets,
rather than from the video. LLM-free: these scripts read the cached per-sample QA
accuracies and BLEU-4 of the decoded predictions.

```bash
python src/experiments/overfitting/training_likeness_trends.py           # the CSVs below
python src/visualization/overfitting_onecol.py --view sensitivity        # Fig. sensitivity
python src/visualization/overfitting_onecol.py --view retained           # Fig. retained
python src/experiments/overfitting/qa_distribution.py                    # Fig. performancedist
```

**`training_likeness_trends.py`.** Training-likeness of a test reference is the maximum
character-level similarity (`rapidfuzz` `fuzz.ratio`, 0-100) to any training target,
following Alkain et al. (2026). The script scores every reference, then reports BLEU-4 and QA
against it: per likeness bin, as a sliding-window local slope (the `sensitivity` view,
as % of the model's own full-set score per likeness point), and as the retained
fraction R_m(f) = C_m(f) / C_m(1) when the test set is admitted least training-like
first (the `retained` view). The CSL-Daily corpus mean (46.7) matches the published
value; Phoenix-2014T comes out at 72.8 (see `src/metrics/train_overlap.py`). Outputs:
`results/main/overfitting/training_likeness_*.csv`; the script draws no figures.

**`overfitting_onecol.py`** redraws the two paper figures from those CSVs.

**`qa_distribution.py`.** The per-instance distributions of sentence BLEU-4 and QA
accuracy for each model, over the same question-bearing samples. Sentence BLEU-4 is
computed from the decoded predictions when they are on disk and read from the
text-free `sentence_bleu_baseline_<dataset>.csv` otherwise.
