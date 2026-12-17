# QA banks

One question bank per dataset, generated with Qwen2.5-32B-Instruct-AWQ (`qwen2.5-32b`):
the banks behind the paper's QA results. Gzipped JSON Lines; `zcat phoenix.jsonl.gz | head`,
or `bank_io.read_bank` below, which reads both forms.

| File | Benchmark | Questions | Used for |
|---|---|---|---|
| `phoenix.jsonl.gz` | Phoenix-2014T test | 5,934 | Tab. combined_results |
| `csl.jsonl.gz` | CSL-Daily test | 7,992 | Tab. combined_results |
| `opusparcus.jsonl.gz` | OpusParcus (GEM), validation + test, 6 languages | 61,432 | Tab. validation, Figs. oprank, opsim |
| `pawsx.jsonl.gz` | PAWS-X test, 7 languages | 153,157 | Tab. validation, Tab. pawsx_flip |
| `wmt.jsonl.gz` | WMT newstest 2011-2019, TED and WMT20-24 MQM test sets, 250 segments each | 192,085 | Tab. questiongeneration, Fig. wmt |

In the multi-part banks, `set` names the language (OpusParcus, PAWS-X) or the test
set (WMT, e.g. `newstest2014.en-de`). The WMT bank covers 64 test sets and 15,938
references. `qid` is unique within a `set`, so use `(set, qid)` as the key when a bank
holds several sets.

The banks used only for the corruption sweep and the ten stability regenerations are
experiment outputs and sit next to their results, in the same format:
`results/main/ablation_qa_vs_bleu{,_csl}/qwen2.5-32b-corruption/qa_bank.jsonl.gz` and
`results/main/qa_stability/run*/{phoenix,csl}/qwen2.5-32b/qa_bank.jsonl.gz`.

## No reference text

The reference sentences the questions were generated from belong to the benchmarks
and are **not included**. Each row instead carries `ref_sha256`, the SHA-256 of the
exact UTF-8 reference string. With your own copy of the benchmark, rebuild the
reference as below and check it against the hash before using a row: a question is
only valid for the reference it was generated from.

```json
{"qid": "cd7243737b561e2e", "seg_id": "test/01April_2010_Thursday_heute-6704",
 "set": "phoenix", "pair": "de", "line": 0,
 "ref_sha256": "1c163b66...", "question": "...", "correct_answer": "aber",
 "options": ["...", "not stated"], "gold_index": 0}
```

`options` holds the correct answer, the distractors and the language's *not stated*
sentinel; `gold_index` points at the correct one. `pair` is the language or language
pair, and `line` is the segment's index in the list the bank was built from (for WMT,
the 250 sampled segments); use `seg_id` to find the reference. Answers are spans of the reference,
so `correct_answer` and `options` quote short fragments of it.

## Rebuilding the reference for a `seg_id`

Every recipe below reproduces all hashes in these files.

| Benchmark | `seg_id` | Reference string |
|---|---|---|
| Phoenix-2014T | `test/<name>` | `translation` column of `PHOENIX-2014-T.test.corpus.csv` (`\|`-separated), stripped, a final ` .` removed, lowercased |
| CSL-Daily | `<name>` | `"".join(label_char)` of that record in `csl2020ct_v2.pkl` |
| OpusParcus | `gem_id` | `sent1.strip()` of the GEM release, `<lang>.{validation,test}.jsonl` |
| PAWS-X | `id` | `sentence1` of the test pair (`python src/data/fetch/fetch_paws.py`) |
| WMT newstest | 1-based line | line `seg_id` of `ref.<tgt>` for that test set, as laid out by `src/data/fetch/fetch_wmt_system_outputs.py` |
| WMT TED, WMT20-24 | MQM segment id | the reference of segment `seg_id` in the MQM release, as read by `WMTSystemOutputLoader` in `src/data/dataloaders/wmt_system_outputs.py` |

## Use

Score a new SLT system on the paper's bank, with your own references in the
prediction files (see docs/USING_THE_METRIC.md):

```bash
python src/experiments/slt/ablation_qa_vs_bleu.py --dataset phoenix \
    --models mymodel --conditions baseline --pred-root runs/preds --out-dir runs/qa \
    --bank data/qa_banks/phoenix.jsonl.gz
```

`src/qa_evaluation/pipeline/bank_io.py` has the hash check (`bind_bank`) for other uses.
After a `--rerun` regenerates a bank, `python scripts/release_qa_banks.py` rewrites
these files and the `qa_bank.jsonl.gz` copies from the experiments' outputs.
