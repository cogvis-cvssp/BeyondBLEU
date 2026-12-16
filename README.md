# Beyond BLEU: A Case for Redefining Sign Language Translation Benchmarks

**Oline Ranum, Edward Fish, Simon Hadfield, Richard Bowden** · WACV 2027

[[Paper (arXiv)](https://arxiv.org/abs/2609.03734)] [[Project page](https://olineranum.github.io/beyondBLEU/)]

BLEU-4 is the primary evaluation metric for sign language translation (SLT), but an
increase in BLEU-4 does not by itself demonstrate improved source understanding.
This repository implements the question-answering (QA) evaluation protocol proposed in
the paper. An open-weight LLM extracts the salient content units of each reference
translation and generates a bank of multiple-choice questions, which are filtered by
automatic quality-control checks. A system's QA score is the fraction of questions
that can be answered correctly from its translations alone.

> **Only need the QA metric?** The [`minimal`](https://github.com/cogvis-cvssp/beyondBLEU/tree/minimal)
> branch contains just the bank-generation and scoring code, without the paper's
> experiments, results or data, and has three Python dependencies:
> `git clone -b minimal https://github.com/cogvis-cvssp/beyondBLEU.git`

## Installation

```bash
git clone https://github.com/cogvis-cvssp/beyondBLEU.git
cd beyondBLEU
pip install -r requirements.txt
python -m spacy download de_dep_news_trf     # German  (Phoenix-2014T)
python -m spacy download zh_core_web_trf     # Chinese (CSL-Daily)
```

## Configuration

Rebuilding the paper's figures and tables from the tracked results requires no
configuration. Generating QA banks, scoring systems and recomputing results from source
depend on machine-specific settings, which are read from a single file, `site.env`, in
the repository root. The file is gitignored and is created from the tracked template:

```bash
bash scripts/setup_site.sh        # prompts for each value; alternatively: cp site.env.template site.env
```

Each line has the form `KEY=VALUE`. An empty value selects the default, and a variable
exported in the shell takes precedence over the file. All paths are resolved in
[src/bootstrap.py](src/bootstrap.py); a stage whose input is missing fails and names the
variable to set.

| Group | Variables | Required for |
|---|---|---|
| LLM server | `BEYONDBLEU_VLLM_URL` (default `http://localhost:8000`), `BEYONDBLEU_VLLM_ENV` (conda env with vLLM, default `vllm`), `BEYONDBLEU_VLLM_MAX_NUM_SEQS` (cap on concurrent requests, default vLLM's own) | QA bank generation and scoring |
| Text corpora | `BEYONDBLEU_DATA_ROOT` (WMT, MQM, OpusParcus), `BEYONDBLEU_PAWS_ROOT` (PAWS / PAWS-X) | the QA metric study |
| SLT data and models | `BEYONDBLEU_SLT_CHECKPOINTS`, `BEYONDBLEU_SLT_PHOENIX`, `BEYONDBLEU_SLT_CSLDAILY`, `BEYONDBLEU_SLT_LABELS`, `SLT_SEG_ROOT` | decoding SLT models and the input-corruption experiments |
| External root | `BEYONDBLEU_EXTERNAL` (default `external/`) | parent directory of every data default |

Every data default lies under `external/`, so symlinking existing data into that
directory works without editing `site.env`. The complete list of variables, with
descriptions and defaults, is in [site.env.template](site.env.template).

**Spatial masks.** The face and hand masks used by the spatial input corruptions are not
distributed. The paper's masks were produced with the
[FASHN Human Parser](https://huggingface.co/fashn-ai/fashn-human-parser). Recomputing the
masking conditions requires one `.npz` file per test video, at
`$SLT_SEG_ROOT/phoenix/test/<video>.npz` or `$SLT_SEG_ROOT/csl/<video>.npz`, containing
boolean `face` and `hands` arrays of shape (frames, height, width) at the original frame
resolution. The bounding-box variants are derived from these masks when they are loaded.
If the masks are missing, the decoder stops before decoding and prints these
instructions.

## Checkpoints

Decoding the six SLT systems (only needed for `--rerun` and for the input-corruption
experiments) requires their trained weights. This repository does not redistribute them.
Download each from its original release and follow that release's license:

| System | Source |
|---|---|
| GFSLT-VLP, SignCL, CiCo, FLA-LLM, C2RL | the SLTBaselines benchmark of Sincan et al. (2025), [ozgemercanoglu/sltbaselines](https://github.com/ozgemercanoglu/sltbaselines): one checkpoint per model and dataset, with the trimmed mBART and tokeniser shipped in the same release |
| SingleStream | the TwoStreamNetwork release of Chen et al. (2022), [FangyunWei/SLRT](https://github.com/FangyunWei/SLRT/tree/main/TwoStreamNetwork): the video-only (SingleStream) S2T and S2G checkpoints for each dataset, the pretrained S3D backbones and the language-specific mBART |

Place them under `BEYONDBLEU_SLT_CHECKPOINTS` (default `external/checkpoints/`):

```
<gfslt_vlp|signcl|cico|fla_llm|c2rl>/<phoenix|csl>/best_checkpoint.pth
mbart/<phoenix|csl>/{MBart_trimmed,mytran}
singlestream/<phoenix|csl>/{s2t,s2g}/best.ckpt
shared/s3ds_actioncls_ckpt
shared/s3ds_glosscls_ckpt
shared/mBart_de/        # with gloss_embeddings.bin, gloss2ids.pkl, map_ids.pkl
shared/mBart_zh/
```

Rename the downloaded files to this layout. The model code needed for inference is
included under [src/models/slt/vendor/](src/models/slt/vendor/). It runs in its own
environment, pinned in [requirements-slt.txt](requirements-slt.txt) (Python 3.11, the
versions the paper's predictions were decoded with); point `PY_SLT` in `site.env` at it.

## Serving the LLM

Generating a QA bank and scoring system outputs both require an LLM, served locally with
[vLLM](https://github.com/vllm-project/vllm) through its OpenAI-compatible API at
`BEYONDBLEU_VLLM_URL`. Clients query the endpoint for the served model, so no model name
needs to be passed. All results in the paper were obtained with Qwen2.5-32B-Instruct-AWQ
on a single 32 GB GPU:

```bash
bash src/server/serve_qwen.sh     # serves Qwen2.5-32B-Instruct-AWQ on the port in BEYONDBLEU_VLLM_URL
```

The answerer-independence appendix re-answers the banks with two other LLMs, each served
in turn by `bash src/server/serve_answerer.sh gpt-oss-20b` or `... gemma-4-26b`.

## Applying the QA metric to a new dataset

[src/qa_evaluation/qa_eval.py](src/qa_evaluation/qa_eval.py) builds a QA bank from any
set of references and scores system outputs on that bank. Inputs are either `.txt`
files, with one sentence per line and the line number as id, or `.jsonl` files with
`{"id": ..., "reference": ...}` (references) or `{"id": ..., "hypothesis": ...}` (system
outputs) per line. Every reference id must be present in each system file; the file name
without its extension identifies the system. The same script, with a worked example, is
all that the [`minimal`](https://github.com/cogvis-cvssp/beyondBLEU/tree/minimal) branch
contains.

```bash
# 1. Build the QA bank from the references
python src/qa_evaluation/qa_eval.py --lang en --references refs.txt --out-dir runs/mydata

# 2. Score systems on that bank (reuse it with --bank so every system sees the same questions)
python src/qa_evaluation/qa_eval.py --lang en --references refs.txt \
    --bank runs/mydata/qwen2.5-32b/questions.jsonl \
    --systems sysA.txt sysB.txt --out-dir runs/mydata
```

Output goes to `<out-dir>/<model>/`:

- `questions.jsonl`: the QA bank (written only when it is generated, not with `--bank`).
- `scores.json`: per system, QA (pooled over questions, the paper's headline number) and
  corpus BLEU-4, both computed on the references that carry at least one question, with
  per-segment counts. BLEU-4 uses sacreBLEU with the `13a` tokenizer, `zh` for Chinese
  and `char` for Japanese and Korean.
- `cache.jsonl`: the LLM's responses, so a rerun is free and resumes after a crash.

Bank generation follows the paper's Section 5. The LLM extracts content units in
nine categories and generates questions and four distractors for each unit. Every item
then has to pass three QC gates: round-trip, world-knowledge probe and ambiguity. Each
item has six options, and the last one is a language-specific *not stated* sentinel:

```json
{"qid": "...", "seg_id": "...", "reference": "aber erfreuliche nachricht",
 "question": "Wie ist die Nachricht?", "correct_answer": "erfreuliche",
 "options": ["bedrohliche", "langweilige", "beunruhigende", "enttäuschte", "erfreuliche", "nicht genannt"],
 "gold_index": 4}
```

Supported languages are en, de, fr, es, fi, ru, sv, zh, ja and ko. All languages share
one multilingual prompt set in [src/prompts/](src/prompts/). To add a language, register
its "not stated" string in `NOT_STATED` in
[src/prompts/registry.py](src/prompts/registry.py).

> **Compare systems on the same bank.** Question generation includes a sampled pass, so a
> regenerated bank is a different bank. Across ten regenerations, the QA score of a fixed
> system has a standard deviation of 0.11 to 0.34 points. Treat sub-point differences
> between single runs as noise.

### Scoring a new SLT model on Phoenix-2014T or CSL-Daily

To compare against the paper's six systems, score your model on the released bank for
that benchmark. Write its test-set output to
`<pred-root>/<model>/ablation_predictions/<phoenix|csl>/baseline.json`:

```json
{"model": "mymodel", "dataset": "phoenix", "condition": "baseline",
 "predictions": [{"sample_id": "test/25October_2010_Monday_tagesschau-17",
                  "prediction": "...", "reference": "..."}]}
```

The released banks do not contain the reference sentences, which belong to the
benchmarks. Take `sample_id` and `reference` from your own copy of the dataset, following
the per-benchmark recipe in [data/qa_banks/README.md](data/qa_banks/README.md). Each
question stores the SHA-256 of the reference it was generated from, and a sample whose
reference does not match is skipped with a warning. Then run:

```bash
python src/experiments/slt/ablation_qa_vs_bleu.py --dataset phoenix \
    --models mymodel --conditions baseline \
    --pred-root runs/preds --out-dir runs/qa \
    --bank data/qa_banks/phoenix.jsonl.gz
# CSL-Daily: --dataset csl --bank data/qa_banks/csl.jsonl.gz
```

Always pass `--out-dir`, because the default writes into the paper's own results. The
`qa` and `bleu4` columns in `runs/qa/qwen2.5-32b/tables.txt` are computed exactly as in
the paper's main results table, including its dataset-specific BLEU-4 conventions.

## Released QA banks

The banks behind the paper's QA results on Phoenix-2014T, CSL-Daily, OpusParcus, PAWS-X
and WMT are in [data/qa_banks/](data/qa_banks/), generated with
Qwen2.5-32B-Instruct-AWQ and stored as gzipped JSON Lines. The paraphrase-invariance
banks (WMT19 paraphrased references, WMT21 multi-reference) are not released; they are
regenerated by `src/experiments/qa/paraphrase_invariance.py`. Rows follow
the format above, except that the reference sentence is replaced by its SHA-256
(`ref_sha256`); both `qa_eval.py --bank` and the SLT driver check references against it.

| File | Benchmark | Languages | Questions |
|---|---|---|---|
| `phoenix.jsonl.gz` | Phoenix-2014T test | de | 5,934 (641 references) |
| `csl.jsonl.gz` | CSL-Daily test | zh | 7,992 (1,175 references) |
| `opusparcus.jsonl.gz` | OpusParcus, validation and test | de, en, fi, fr, ru, sv | 61,432 |
| `pawsx.jsonl.gz` | PAWS-X test | de, en, es, fr, ja, ko, zh | 153,157 |
| `wmt.jsonl.gz` | WMT newstest 2011-2019, TED and WMT20-24 MQM test sets | 64 test sets | 192,085 (15,938 references) |

The banks of the ten stability regenerations and of the corruption sweep are stored with
their results, under `results/main/qa_stability/` and
`results/main/ablation_qa_vs_bleu{,_csl}/qwen2.5-32b-corruption/`.
[data/qa_banks/README.md](data/qa_banks/README.md) describes the fields and how to
rebuild each reference from the original benchmark.

## Reproducing the paper

The figures and tables are rebuilt by two drivers, one for the main paper and one for the
supplementary material. Run them from the repository root:

```bash
bash experiments/main/run.sh                       # main paper, Sections 3-6
bash experiments/appendix/run.sh                   # supplementary material
bash experiments/run_all.sh                        # both, in that order
```

| Driver | Paper | Rebuilds |
|---|---|---|
| `experiments/main/run.sh` | Sec. 3: Preliminaries | BLEU-4 retention under input corruption |
| | Sec. 4: Implications for SLT evaluation | POS distribution and BLEU-4 attribution; content and function words surviving corruption |
| | Sec. 5: Measuring content preservation | question-generation and validation tables; paraphrase-ranking, similarity and WMT figures |
| | Sec. 6: QA-based evaluation for SLT | cost and stability tables, sensitivity to training-likeness, main SLT results table |
| `experiments/appendix/run.sh` | Supplementary material | input-corruption mask variants and QA retention, word distributions, human evaluation, per-language yield, coverage and validation, run-to-run stability, per-instance distributions, training-likeness |

Each driver supports two modes:

| Mode | What it does | Requirements |
|---|---|---|
| `--retrieve` *(default)* | Rebuilds every figure and table from the tracked results in a few minutes. | No GPU, LLM server or external data. |
| `--rerun` | Recomputes from source. | The LLM server, a GPU and external data. Stages fail loudly if anything is missing. |

Results are written to `results/main/` and `results/appendix/`. The `README.md` in each
maps every figure and table, by its label in the paper, to the file that holds it.
`--rerun` requires the settings described in [Configuration](#configuration) and the
[Checkpoints](#checkpoints). The appendix driver reuses the decoded
predictions and QA results that the main driver produces, so with `--rerun` the main
driver must be run first. The human-evaluation annotation packs are not released, so the
two human-evaluation tables are provided as tracked results only.

## License

The code, the released question banks and the results are for non-commercial research
use only; see [LICENSE](LICENSE). The vendored model code under
[src/models/slt/vendor/](src/models/slt/vendor/) remains under its authors' terms, and the
benchmarks, checkpoints and LLM are governed by their own licenses.

## Citation

```bibtex
@inproceedings{ranum2027beyond,
  title     = {Beyond BLEU: A Case for Redefining Sign Language Translation Benchmarks},
  author    = {Ranum, Oline and Fish, Edward and Hadfield, Simon and Bowden, Richard},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
