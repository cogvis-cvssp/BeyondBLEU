import torch
from transformers import MBartForConditionalGeneration,MBartConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.generation.utils import GenerationMixin
from transformers.file_utils import ModelOutput
from utils.misc import freeze_params, get_logger
from utils.loss import XentLoss
from .Tokenizer import GlossTokenizer_G2T, TextTokenizer
import pickle, math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

def load_from_pretrained_ckpt(model, pretrained_ckpt):
    checkpoint = torch.load(pretrained_ckpt, map_location='cpu')['model_state']
    load_dict = {}
    for k,v in checkpoint.items():
        if 'translation_network' in k and not 'gloss_embedding' in k:
            load_dict[k.replace('translation_network.model.','')] = v
    model.load_state_dict(load_dict)
    return

class MBart_Ensemble(GenerationMixin, PreTrainedModel):
    def __init__(self, cfg):
        config = MBartConfig.from_pretrained(cfg['pretrained_model_name_or_path'])
        super().__init__(config)
        self.logger = get_logger()
        self.model_list  = []
        for ii,ckpt_path in enumerate(cfg['load_ckpts']):
            model = MBartForConditionalGeneration.from_pretrained(
                cfg['pretrained_model_name_or_path'],
                **cfg.get('overwrite_cfg', {}))
            load_from_pretrained_ckpt(model, ckpt_path)
            self.logger.info(f'Load Translation Network {ii} from {ckpt_path}')
            self.model_list.append(model)
        self.model_list = torch.nn.ModuleList(self.model_list)

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        # Disable framework cache setup; we manage a per-model cache list ourselves.
        return False

    def _validate_model_kwargs(self, model_kwargs: Dict[str, Any]):
        # inputs_embeds and attention_mask are consumed by
        # _prepare_encoder_decoder_kwargs_for_generation before prepare_inputs_for_generation
        # sees them, so the framework validator would incorrectly flag them as unused.
        for key in ("inputs_embeds", "attention_mask"):
            model_kwargs.pop(key, None)
        super()._validate_model_kwargs(model_kwargs)

    def _prepare_encoder_decoder_kwargs_for_generation(
        self, inputs_tensor: torch.Tensor, model_kwargs, model_input_name=None, generation_config=None
    ) -> Dict[str, Any]:
        if "encoder_outputs" not in model_kwargs:
            encoder_outputs_list = []
            for model_id, model in enumerate(self.model_list):
                encoder = model.get_encoder()
                encoder_kwargs = {
                    k: v for k, v in model_kwargs.items()
                    if not (k.startswith("decoder_") or k.startswith("cross_attn") or k.endswith("_list"))
                }
                encoder_kwargs['inputs_embeds'] = model_kwargs['inputs_embeds_list'][model_id]
                encoder_kwargs['attention_mask'] = model_kwargs['attention_mask_list'][model_id]
                # Do not pass inputs_tensor positionally: encoder first arg is input_ids,
                # but we supply inputs_embeds — passing both raises ValueError.
                encoder_outputs: ModelOutput = encoder(return_dict=True, **encoder_kwargs)
                encoder_outputs_list.append(encoder_outputs)
            model_kwargs['encoder_outputs_list'] = encoder_outputs_list
            model_kwargs['encoder_outputs'] = encoder_outputs_list[0]
        return model_kwargs

    @staticmethod
    def _expand_inputs_for_generation(
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: Optional[torch.LongTensor] = None,
        **model_kwargs,
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        # Let parent expand input_ids, regular tensor model_kwargs, and encoder_outputs[0].
        input_ids, model_kwargs = GenerationMixin._expand_inputs_for_generation(
            expand_size=expand_size,
            is_encoder_decoder=is_encoder_decoder,
            input_ids=input_ids,
            **model_kwargs,
        )
        if expand_size > 1:
            # Expand per-stream attention masks (parent only expanded model_kwargs["attention_mask"]).
            if "attention_mask_list" in model_kwargs:
                model_kwargs["attention_mask_list"] = [
                    am.repeat_interleave(expand_size, dim=0)
                    for am in model_kwargs["attention_mask_list"]
                ]
            # Expand per-stream inputs_embeds (no longer used after encoding, but keep shapes consistent).
            if "inputs_embeds_list" in model_kwargs:
                model_kwargs["inputs_embeds_list"] = [
                    ie.repeat_interleave(expand_size, dim=0)
                    for ie in model_kwargs["inputs_embeds_list"]
                ]
            # Expand encoder_outputs_list[1:]; index 0 was already expanded by parent via encoder_outputs.
            if "encoder_outputs_list" in model_kwargs:
                for eo in model_kwargs["encoder_outputs_list"][1:]:
                    eo["last_hidden_state"] = eo.last_hidden_state.repeat_interleave(expand_size, dim=0)
        return input_ids, model_kwargs

    def prepare_inputs_for_generation(
        self,
        decoder_input_ids,
        inputs_embeds_list,
        encoder_outputs_list,
        attention_mask_list,
        past_key_values=None,
        use_cache=None,
        head_mask=None,
        decoder_head_mask=None,
        cross_attn_head_mask=None,
        **kwargs
    ):
        if past_key_values is not None:
            assert isinstance(past_key_values, list)
            decoder_input_ids = decoder_input_ids[:, -1:]
        model_kwargs_list = []
        for model_id in range(len(inputs_embeds_list)):
            model_kwargs_list.append({
                "input_ids": None,
                "encoder_outputs": encoder_outputs_list[model_id],
                "past_key_values": past_key_values[model_id] if past_key_values is not None else None,
                "decoder_input_ids": decoder_input_ids,
                "attention_mask": attention_mask_list[model_id],
                "head_mask": head_mask,
                "decoder_head_mask": decoder_head_mask,
                "cross_attn_head_mask": cross_attn_head_mask,
                "use_cache": use_cache,
            })
        return {'model_kwargs_list': model_kwargs_list}

    def forward(self, model_kwargs_list, **other_kwargs):
        outputs_list = []
        for model_id, model_kwargs in enumerate(model_kwargs_list):
            outputs = self.model_list[model_id](**model_kwargs, **other_kwargs)
            outputs_list.append(outputs)
        outputs.logits = sum([o.logits.softmax(dim=-1) for o in outputs_list]).log()
        # Store per-model caches under past_key_values_list; _update_model_kwargs_for_generation
        # picks this up and stores the list under model_kwargs["past_key_values"].
        outputs['past_key_values_list'] = [o.past_key_values for o in outputs_list]
        outputs['encoder_last_hidden_state_list'] = [o.encoder_last_hidden_state for o in outputs_list]
        return outputs

    @staticmethod
    def _update_model_kwargs_for_generation(
        outputs: ModelOutput, model_kwargs: Dict[str, Any],
        is_encoder_decoder: bool = False, num_new_tokens: int = 1,
    ) -> Dict[str, Any]:
        # Store the per-model cache list under the standard key so _reorder_cache receives it.
        if "past_key_values_list" in outputs:
            model_kwargs["past_key_values"] = outputs.past_key_values_list
        return model_kwargs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        # past_key_values is a list of per-model DynamicCache objects.
        for cache in past_key_values:
            if cache is not None:
                cache.reorder_cache(beam_idx)
        return past_key_values

class TranslationNetwork_Ensemble(PreTrainedModel):
    def __init__(self, cfg) -> None:
        config = MBartConfig.from_pretrained(cfg['pretrained_model_name_or_path'])
        super().__init__(config)
        self.logger = get_logger()   
        self.text_tokenizer = TextTokenizer(tokenizer_cfg=cfg['TextTokenizer'])
        self.logger.info('Initialize translation network from {}'.format(cfg['pretrained_model_name_or_path']))
        self.model = MBart_Ensemble(cfg)
        self.translation_loss_fun = XentLoss(
            pad_index=self.text_tokenizer.pad_index, 
            smoothing=cfg['label_smoothing'])

    def forward(self, inputs_embeds_list, attention_mask_list, **kwargs):
        output_dict = {}
        for model_id, model in enumerate(self.model.model_list):
            output_dict_ = model(
                inputs_embeds=inputs_embeds_list[model_id].to(kwargs['labels'].device),
                attention_mask=attention_mask_list[model_id].to(kwargs['labels'].device),
                **kwargs,
                return_dict=True
            )
            log_prob = torch.nn.functional.log_softmax(output_dict_['logits'], dim=-1)  # B, T, L
            batch_loss_sum = self.translation_loss_fun(log_probs=log_prob,targets=kwargs['labels'])
            output_dict[f'model_{model_id}_translation_loss'] = batch_loss_sum/log_prob.shape[0]
        output_dict['transformer_inputs'] = {
            'inputs_embeds_list':inputs_embeds_list,
            'attention_mask_list':attention_mask_list,
            **kwargs}
        return output_dict
    
    def generate(self, 
        inputs_embeds_list, attention_mask_list,
        num_beams, length_penalty, max_length, **kwargs):
        batch_size = attention_mask_list[0].shape[0]
        decoder_input_ids = torch.ones([batch_size,1],dtype=torch.long, device=attention_mask_list[0].device)*self.text_tokenizer.sos_index
        output_dict = self.model.generate(
            inputs_embeds=inputs_embeds_list[0], 
            attention_mask=attention_mask_list[0], 
            decoder_input_ids=decoder_input_ids,
            inputs_embeds_list=inputs_embeds_list,
            attention_mask_list=attention_mask_list,
            num_beams=num_beams, length_penalty=length_penalty, max_length=max_length, 
            return_dict_in_generate=True)
        output_dict['decoded_sequences'] = self.text_tokenizer.batch_decode(output_dict['sequences'])  
        return output_dict
    
