# Beyond BLEU: QA evaluation, minimal

This branch contains only the question-answering (QA) evaluation protocol from
*Beyond BLEU: A Case for Redefining Sign Language Translation Benchmarks* (WACV 2027),
without the paper's experiments, results or data. Use it to build a QA bank for a new
dataset and to score translation systems on it. The full code and the paper's results
are on the [`main`](../../tree/main) branch.

An open-weight LLM extracts the salient content units of each reference translation and
generates multiple-choice questions about them, which are filtered by automatic
quality-control checks. A system's QA score is the fraction of questions answered
correctly from its translations alone.

## Installation

```bash
git clone -b minimal https://github.com/cogvis-cvssp/beyondBLEU.git beyondBLEU-minimal
cd beyondBLEU-minimal
pip install -r requirements.txt
```

The LLM is served by [vLLM](https://github.com/vllm-project/vllm) in its own
environment (`pip install vllm`).

## Serving the LLM

Both building a bank and scoring systems query an LLM through vLLM's OpenAI-compatible
API. The paper used Qwen2.5-32B-Instruct-AWQ on a single 32 GB GPU:

```bash
cp site.env.template site.env        # optional: endpoint, vLLM conda env, request cap
bash src/server/serve_qwen.sh        # serves at BEYONDBLEU_VLLM_URL (default http://localhost:8000)
```

Clients ask the endpoint which model it serves, so no model name needs to be passed.
Any OpenAI-compatible endpoint works with `--backend-url`.

## Usage

References and system outputs are either `.txt` files, one sentence per line with the
line number as id, or `.jsonl` files with `{"id": ..., "reference": ...}` (references)
or `{"id": ..., "hypothesis": ...}` (system outputs) per line. Every reference id must be
present in each system file, and the file name without its extension names the system.

```bash
# 1. Build the QA bank from the references
python src/qa_evaluation/qa_eval.py --lang en --references refs.txt --out-dir runs/mydata

# 2. Score systems on that bank (reuse it with --bank so every system sees the same questions)
python src/qa_evaluation/qa_eval.py --lang en --references refs.txt \
    --bank runs/mydata/qwen2.5-32b/questions.jsonl \
    --systems sysA.txt sysB.txt --out-dir runs/mydata
```

A worked example with six English references and two systems (an exact copy of the
references, and unrelated sentences) is in [examples/](examples/); it should score close
to 100 and close to 0:

```bash
python src/qa_evaluation/qa_eval.py --lang en --references examples/refs.txt --out-dir runs/example
python src/qa_evaluation/qa_eval.py --lang en --references examples/refs.txt \
    --bank runs/example/qwen2.5-32b/questions.jsonl \
    --systems examples/copy.txt examples/unrelated.txt --out-dir runs/example
```

Output goes to `<out-dir>/<model>/`:

- `questions.jsonl`: the QA bank (written only when it is generated, not with `--bank`).
- `scores.json`: per system, QA (pooled over questions) and corpus BLEU-4, both computed
  on the references that carry at least one question, with per-segment counts. BLEU-4
  uses sacreBLEU with the `13a` tokenizer, `zh` for Chinese and `char` for Japanese and
  Korean.
- `cache.jsonl`: the LLM's responses, so a rerun is free and resumes after a crash
  (`--fresh` starts over).

## The question bank

The LLM extracts content units in nine categories and generates a question and four
distractors for each unit. Every item then has to pass three QC gates: round-trip,
world-knowledge probe and ambiguity. Each item has six options, and the last one is a
language-specific *not stated* sentinel:

```json
{"qid": "...", "seg_id": "3", "reference": "The museum will reopen in March after a two-year renovation.",
 "question": "When will the museum reopen?", "correct_answer": "In March",
 "options": ["In June", "In March", "Next year", "In autumn", "In two years", "Not stated"],
 "gold_index": 1}
```

Supported languages are en, de, fr, es, fi, ru, sv, zh, ja and ko. All languages share
one multilingual prompt set in [src/prompts/](src/prompts/). To add a language, register
its "not stated" string in `NOT_STATED` in [src/prompts/registry.py](src/prompts/registry.py).

> **Compare systems on the same bank.** Question generation includes a sampled pass, so a
> regenerated bank is a different bank. In the paper, the QA score of a fixed system
> varied with a standard deviation of 0.11 to 0.34 points across ten regenerated banks.
> Treat sub-point differences between single runs as noise.

## Citation

```bibtex
@inproceedings{ranum2027beyond,
  title     = {Beyond BLEU: A Case for Redefining Sign Language Translation Benchmarks},
  author    = {Ranum, Oline and Fish, Edward and Hadfield, Simon and Bowden, Richard},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
