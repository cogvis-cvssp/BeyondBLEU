# Reproducing the paper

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
[src/bootstrap.py](../src/bootstrap.py); a stage whose input is missing fails and names the
variable to set.

| Group | Variables | Required for |
|---|---|---|
| LLM server | `BEYONDBLEU_VLLM_URL` (default `http://localhost:8000`), `BEYONDBLEU_VLLM_ENV` (conda env with vLLM, default `vllm`), `BEYONDBLEU_VLLM_MAX_NUM_SEQS` (cap on concurrent requests, default vLLM's own) | QA bank generation and scoring |
| Text corpora | `BEYONDBLEU_DATA_ROOT` (WMT, MQM, OpusParcus), `BEYONDBLEU_PAWS_ROOT` (PAWS / PAWS-X) | the QA metric study |
| SLT data and models | `BEYONDBLEU_SLT_CHECKPOINTS`, `BEYONDBLEU_SLT_PHOENIX`, `BEYONDBLEU_SLT_CSLDAILY`, `BEYONDBLEU_SLT_LABELS`, `SLT_SEG_ROOT` | decoding SLT models and the input-corruption experiments |
| External root | `BEYONDBLEU_EXTERNAL` (default `external/`) | parent directory of every data default |

Every data default lies under `external/`, so symlinking existing data into that
directory works without editing `site.env`. The complete list of variables, with
descriptions and defaults, is in [site.env.template](../site.env.template).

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
included under [src/models/slt/vendor/](../src/models/slt/vendor/). It runs in its own
environment, pinned in [requirements-slt.txt](../requirements-slt.txt) (Python 3.11, the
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
