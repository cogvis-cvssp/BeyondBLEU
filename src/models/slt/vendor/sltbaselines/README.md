# sltbaselines (inference subset)

The model code behind five of the paper's six systems: GFSLT-VLP, SignCL, CiCo,
FLA-LLM and C2RL. They share one architecture (ResNet-18 + temporal convolution,
a linear projection, an mBART decoder) and differ only in their trained weights
and decoder size.

- Upstream: [ozgemercanoglu/sltbaselines](https://github.com/ozgemercanoglu/sltbaselines), MIT (`LICENSE`).
- Taken from the fork the paper's predictions were decoded with,
  `ed-fish/sltbaselines` at `0d4cc4a`, file `models/models.py`.

`dataloader/` (frame loading and the test-time crop and resize), `definition.py` and
`utils.py` (the four helpers the dataloader calls) are the inference data path, with
this project's edit making the training-only `vidaug` augmentation optional.
`models.py` keeps only what decoding needs, with the code unchanged:
`FeatureExtracter` (ResNet-18 + `TemporalConv`), `V_encoder`, `config_decoder` and
`gloss_free_model.feature_extract_forward` / `generate`. Removed: the vision-language
pretraining modules (`SLRCLIP`, `TextCLIP`, `ImageCLIP`, `Text_Decoder`,
`VisionEncoder`), the training `forward` and contrastive losses, and an
attention-plotting helper. One behaviour change: the ResNet-18 is built without
downloading ImageNet weights, since every checkpoint carries the trained backbone.

No training code is included. To train, use upstream.
