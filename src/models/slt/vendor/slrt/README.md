# SLRT TwoStreamNetwork (inference subset)

The model code behind SingleStream, the paper's sixth system (raw RGB video, S3D
backbone, visual-language mapper, mBART translation network).

- Upstream: [FangyunWei/SLRT](https://github.com/FangyunWei/SLRT), `TwoStreamNetwork/`
  at `38a4f7b`.
- License: the upstream repository does not state a license. This code is copyright its
  authors (Chen et al., 2022), is not covered by this repository's [LICENSE](../../../../../LICENSE),
  and is included only to provide an inference path for SingleStream. For any other use,
  refer to the upstream repository.
- `modelling/` and `utils/` are the files the SingleStream wrapper
  (`src/models/slt/inference/src/models/singlestream_wrapper.py`) imports, and
  nothing else: no training, dataset or feature-extraction scripts.
- Three files carry compatibility fixes made for this project:
  `modelling/translation_ensemble.py` (generation under current `transformers`),
  `modelling/recognition.py` (TensorFlow optional; it is only needed for CTC
  beam search, not for translation) and `utils/misc.py`.
- `data/csl-daily/gloss2ids.pkl` is the CSL-Daily gloss vocabulary the recognition
  head is built with.

The wrapper puts this directory on `sys.path` only while it builds the model, since
SLRT's top-level `utils` package would otherwise shadow other modules of that name.
