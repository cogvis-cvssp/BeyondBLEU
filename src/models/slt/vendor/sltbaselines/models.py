# Inference subset of sltbaselines' models/models.py (MIT, see LICENSE and README.md
# in this directory). Kept: the visual backbone, the visual-to-mBART projection and
# generation, unchanged. Removed: the pretraining (VLP/CLIP) modules, the training
# forward pass and losses, and an attention-plotting helper.
import math
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, MBartForConditionalGeneration

PAD_IDX = 1   # sltbaselines definition.py: SI_IDX, PAD_IDX, UNK_IDX, BOS_IDX, EOS_IDX = 0..4


def make_resnet(name='resnet18'):
    # Upstream initialises from ImageNet weights (pretrained=True), which downloads
    # them. Every checkpoint carries the trained backbone, so start from no weights.
    if name == 'resnet18':
        model = torchvision.models.resnet18(weights=None)
    else:
        raise ValueError(f'Unsupported backbone {name!r}')
    model.fc = nn.Identity()
    return model


class resnet(nn.Module):
    def __init__(self):
        super(resnet, self).__init__()
        self.resnet = make_resnet(name='resnet18')

    def forward(self, x, lengths):
        x = self.resnet(x)
        x_batch = []
        start = 0
        for length in lengths:
            end = start + length
            x_batch.append(x[start:end])
            start = end
        x = pad_sequence(x_batch, padding_value=PAD_IDX, batch_first=True)
        return x


class TemporalConv(nn.Module):
    def __init__(self, input_size, hidden_size, conv_type=2):
        super(TemporalConv, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.conv_type = conv_type

        if self.conv_type == 0:
            self.kernel_size = ['K3']
        elif self.conv_type == 1:
            self.kernel_size = ['K5', "P2"]
        elif self.conv_type == 2:
            self.kernel_size = ['K5', "P2", 'K5', "P2"]
        elif self.conv_type == 3:
            self.kernel_size = ["P2", "P2"]

        modules = []
        for layer_idx, ks in enumerate(self.kernel_size):
            input_sz = self.input_size if layer_idx == 0 else self.hidden_size
            if ks[0] == 'P':
                modules.append(nn.MaxPool1d(kernel_size=int(ks[1]), ceil_mode=False))
            elif ks[0] == 'K':
                modules.append(
                    nn.Conv1d(input_sz, self.hidden_size, kernel_size=int(ks[1]), stride=1, padding=0)
                )
                modules.append(nn.BatchNorm1d(self.hidden_size))
                modules.append(nn.ReLU(inplace=True))
        self.temporal_conv = nn.Sequential(*modules)

    def forward(self, x):
        x = self.temporal_conv(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class FeatureExtracter(nn.Module):
    def __init__(self, frozen=False):
        super(FeatureExtracter, self).__init__()
        self.conv_2d = resnet()
        self.conv_1d = TemporalConv(input_size=512, hidden_size=1024, conv_type=2)

        if frozen:
            for param in self.conv_2d.parameters():
                param.requires_grad = False
            for param in self.conv_1d.parameters():
                param.requires_grad = False

    def forward(self, src: Tensor, src_length_batch):
        mid_features = self.conv_2d(src, src_length_batch)
        src = self.conv_1d(mid_features)
        return src, mid_features


def config_decoder(config):
    decoder_type = config["model"].get("decoder_type", "LD")

    if decoder_type == 'LD':
        ve_path = Path(config['model']['visual_encoder'])
        if (ve_path / 'config.json').exists():
            return MBartForConditionalGeneration.from_pretrained(str(ve_path), ignore_mismatched_sizes=True)
        # visual_encoder dir has weights but no config files: load the config from the
        # fallback dir, sized to the checkpoint's vocabulary. The full checkpoint loaded
        # afterwards overwrites every weight.
        cfg_fallback = config['model'].get('visual_encoder_config_fallback')
        if not cfg_fallback:
            raise ValueError(f"No config.json in {ve_path} and no visual_encoder_config_fallback set.")
        weights_file = ve_path / "pytorch_model.bin"
        model_config = AutoConfig.from_pretrained(Path(cfg_fallback))
        if weights_file.exists():
            sd = torch.load(str(weights_file), map_location="cpu")
            embed_key = next((k for k in sd if "embed_tokens.weight" in k), None)
            if embed_key is not None:
                model_config.vocab_size = sd[embed_key].shape[0]
        return MBartForConditionalGeneration.from_pretrained(
            cfg_fallback, ignore_mismatched_sizes=True, config=model_config,
        )
    if decoder_type == 'LLMD':
        import json
        llmd_cfg = json.loads((Path(config['model']['transformer']) / 'LLMD_config.json').read_text())
        return MBartForConditionalGeneration.from_pretrained(
            config['model']['transformer'], ignore_mismatched_sizes=True, config=AutoConfig.for_model(**llmd_cfg))
    # full 12-layer mBART
    model_config = AutoConfig.from_pretrained(Path(config['model']['transformer']))
    if decoder_type == "mbart_12layers_dropout0.3":
        model_config.dropout = 0.3
    elif decoder_type != "mbart_12layers":
        raise ValueError(f"Unknown decoder_type {decoder_type!r}")
    return MBartForConditionalGeneration.from_pretrained(
        config['model']['transformer'], ignore_mismatched_sizes=True, config=model_config)


class gloss_free_model(nn.Module):
    def __init__(self, config, args, embed_dim=1024, pretrain=None):
        super(gloss_free_model, self).__init__()
        self.config = config
        self.args = args
        self.model_type = args.model_type

        self.backbone = FeatureExtracter(frozen=args.frozenFeatureExtractor)
        self.mbart = config_decoder(config)

        if config['model']['sign_proj']:
            self.sign_emb = V_encoder(emb_size=embed_dim, feature_size=embed_dim, config=config)
            self.embed_scale = math.sqrt(embed_dim) if config['training']['scale_embedding'] else 1.0
        else:
            self.sign_emb = nn.Identity()
            self.embed_scale = 1.0

    def feature_extract_forward(self, src_input):
        attention_mask = src_input['attention_mask']

        img_features, mid_features = self.backbone(src_input['input_ids'].cuda(), src_input['src_length_batch'])
        # img_features: [B, T/4, 1024]; mid_features: [B, T, 1024]

        # VL adapter
        inputs_embeds = self.sign_emb(img_features)
        inputs_embeds = self.embed_scale * inputs_embeds

        return inputs_embeds, attention_mask, mid_features

    def generate(self, src_input, max_new_tokens, num_beams, decoder_start_token_id,
                 num_return_sequences=1, do_sample=False, temperature=None, top_p=None,
                 top_k=None, inputs_embeds=None, attention_mask=None):
        if inputs_embeds is None:
            inputs_embeds, attention_mask, _ = self.feature_extract_forward(src_input)

        kw = {}
        if do_sample:
            if temperature is not None:
                kw["temperature"] = temperature
            if top_p is not None:
                kw["top_p"] = top_p
            if top_k is not None:
                kw["top_k"] = top_k

        return self.mbart.generate(inputs_embeds=inputs_embeds,
                                   attention_mask=attention_mask.cuda(), max_new_tokens=max_new_tokens,
                                   num_beams=num_beams,
                                   decoder_start_token_id=decoder_start_token_id,
                                   num_return_sequences=num_return_sequences, do_sample=do_sample,
                                   **kw)


class V_encoder(nn.Module):
    def __init__(self, emb_size, feature_size, config):
        super(V_encoder, self).__init__()

        self.config = config
        self.normalization = config["model"].get("sign_proj_normalization", "BN")
        modules = []
        if self.normalization == "BN":
            modules.append(nn.BatchNorm1d(emb_size))
        elif self.normalization == "LN":
            modules.append(nn.LayerNorm(emb_size))
        modules.append(nn.ReLU(inplace=True))

        self.src_emb = nn.Linear(feature_size, emb_size)
        self.bn_ac = nn.Sequential(*modules)

        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
            elif isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, src):
        src = self.src_emb(src)
        if self.normalization == "LN":
            src = self.bn_ac(src)
        else:
            src = self.bn_ac(src.permute(0, 2, 1)).permute(0, 2, 1)
        return src
