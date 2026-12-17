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

## Using the QA metric

Serve the LLM with [vLLM](https://github.com/vllm-project/vllm) (the paper uses
Qwen2.5-32B-Instruct-AWQ on one 32 GB GPU), build a question bank from your references,
then score systems on it:

```bash
bash src/server/serve_qwen.sh

python src/qa_evaluation/qa_eval.py --lang en --references refs.txt --out-dir runs/mydata
python src/qa_evaluation/qa_eval.py --lang en --references refs.txt \
    --bank runs/mydata/qwen2.5-32b/questions.jsonl \
    --systems sysA.txt sysB.txt --out-dir runs/mydata
```

Inputs have one sentence per line. Supported languages: en, de, fr, es, fi, ru, sv, zh,
ja and ko. Always compare systems on the same bank, since a regenerated bank contains
different questions.

[docs/USING_THE_METRIC.md](docs/USING_THE_METRIC.md) covers the input and output formats,
adding a language, and scoring a new SLT model on the paper's Phoenix-2014T and CSL-Daily
banks.

## Released QA banks

[data/qa_banks/](data/qa_banks/) holds the paper's banks for Phoenix-2014T, CSL-Daily,
OpusParcus, PAWS-X and WMT. Reference sentences are not included, as they belong to the
benchmarks; each question carries a hash to check your own copy against.

## Reproducing the paper

```bash
bash experiments/run_all.sh
```

This rebuilds the figures and tables from the tracked results in under a minute, with no
GPU, LLM or external data. Each one is listed by its label in the paper in
[results/main/README.md](results/main/README.md) and
[results/appendix/README.md](results/appendix/README.md).

Recomputing from source (`--rerun`) also needs the datasets, model checkpoints and a GPU;
see [docs/REPRODUCING.md](docs/REPRODUCING.md).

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
