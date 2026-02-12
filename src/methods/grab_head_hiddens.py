import torch
from typing import Optional, Tuple
from transformers import Cache
from transformers.models.mistral import modeling_mistral
from transformers.models.llama import modeling_llama
from transformers.models.qwen2 import modeling_qwen2
import os
from functools import wraps
from collections import defaultdict
from dataclasses import dataclass
from .llm_base import LLMBase
import pandas as pd

class GrabHeadHiddens:
    def __init__(self, layers=32, shard_size=32,  path='./hiddens/', save_device=True):
        
        self.layers = layers
        self.shard_pointer = 0
        self.hiddens = []
        self.hiddens_of_analysis_sites = []
        self.attn_mask = None
        self.shard_size = shard_size
        self.path = path
        self.prompt_size = None
        self.save_device = save_device


    @property
    def size(self):
        if self.hiddens[-1] is not None:
            return self.hiddens[-1].shape[0]
        else:
            return 0

    def highlight_answer(self, attn_mask, X):
        attn_mask = attn_mask.detach().cpu()
        for b, start_idx in enumerate(X):
            attn_mask[b, -start_idx:] = 2
        if self.attn_mask is None:
            self.attn_mask = attn_mask
        else:
            self.attn_mask = torch.cat((self.attn_mask, attn_mask), dim=0)
    
    def save(self):
        torch.save(self.hiddens, os.path.join(self.path, f"hiddens_shard{self.shard_pointer}"))
        torch.save(self.attn_mask, os.path.join(self.path, f"mask_shard{self.shard_pointer}"))
        self.shard_pointer += 1
        self.reset()

    def reset(self):
        for hidden in self.hiddens:
            del hidden
        del self.attn_mask
        self.hiddens = []
        for head_hidden in self.hiddens_of_analysis_sites:
            del head_hidden
        self.hiddens_of_analysis_sites = []
        self.hiddens_idxs = []

        self.attn_mask = None
        self.layer_idx = 0

    def grab_hiddens(self, attn_forward):
        @wraps(attn_forward)
        def wrapper(*args, **kwargs):
            output, heads_hidden, layer_idx = attn_forward(*args, **kwargs)
            heads_hidden = heads_hidden.detach()
            self.hiddens.append(heads_hidden)
            return output
        return wrapper
        
    def grab_analysis_sites(self, attn_forward):
        @wraps(attn_forward)
        def wrapper(*args, **kwargs):
            if self.analysis_sites is None:
                raise ValueError("analysis_sites as attribute is required")

            # TODO: Why continue LLM inference if all the required hidden states have already been taken?
            output, heads_hidden, layer_idx = attn_forward(*args, **kwargs)
            heads_hidden = heads_hidden.detach()
            if not self.save_device:
                heads_hidden = heads_hidden.cpu()
            for head_idx in self.analysis_sites_dict[layer_idx]:
                self.hiddens_idxs.append((layer_idx, head_idx))
                self.hiddens_of_analysis_sites.append(heads_hidden[:, :, head_idx])
            return output
        return wrapper

    def get_ordered_analysis_sites(self):
        _idxs = list(range(len(self.hiddens_idxs)))
        _sorted_idxs = sorted(_idxs, key=lambda x: self.analysis_sites.index(self.hiddens_idxs[x]))
        return [self.hiddens_of_analysis_sites[idx] for idx in _sorted_idxs]

    def set_analysis_sites(self, analysis_sites):
        self.analysis_sites = list(analysis_sites)
        self.analysis_sites_dict = self.analysis_sites_list2dict(analysis_sites)        
    
    @staticmethod
    def analysis_sites_list2dict(analysis_sites):
        analysis_sites_dict = defaultdict(list)
        for layer_idx, head_idx in analysis_sites:
            analysis_sites_dict[layer_idx].append(head_idx)
        return analysis_sites_dict


def mistral_attn_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = modeling_mistral.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = modeling_mistral.repeat_kv(key_states, self.num_key_value_groups)
        value_states = modeling_mistral.repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = causal_mask[:, :, :, : key_states.shape[-2]]

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and causal_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
        # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
        is_causal = True if causal_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        hiddens = attn_output.clone()
        attn_output = attn_output.view(bsz, q_len, -1)
    

    
        attn_output = self.o_proj(attn_output)
        
    
        return (attn_output, None, past_key_value), hiddens, self.layer_idx

def llama_attn_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = modeling_mistral.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = modeling_mistral.repeat_kv(key_states, self.num_key_value_groups)
        value_states = modeling_mistral.repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = causal_mask[:, :, :, : key_states.shape[-2]]

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and causal_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
        # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
        is_causal = True if causal_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        hiddens = attn_output.clone()
        attn_output = attn_output.view(bsz, q_len, -1)

        
    
        attn_output = self.o_proj(attn_output)
        
    
        return (attn_output, None, past_key_value), hiddens, self.layer_idx


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def qwen_2_attn_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    if output_attentions:
        # TODO: Improve this warning with e.g. `model.config.attn_implementation = "manual"` once this is implemented.
        return super().forward(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )

    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)

    causal_mask = attention_mask
    if attention_mask is not None:  # no matter the length, we just slice it
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

    # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
    # Reference: https://github.com/pytorch/pytorch/issues/112577.
    if query_states.device.type == "cuda" and attention_mask is not None:
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()

    # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
    # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
    # The q_len > 1 is necessary to match with AttentionMaskConverter.to_causal_4d that does not create a causal mask in case q_len == 1.
    is_causal = True if causal_mask is None and q_len > 1 else False

    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=causal_mask,
        dropout_p=self.attention_dropout if self.training else 0.0,
        is_causal=is_causal,
    )

    attn_output = attn_output.transpose(1, 2).contiguous()
    hiddens = attn_output.clone()
    attn_output = attn_output.view(bsz, q_len, self.hidden_size)

    attn_output = self.o_proj(attn_output)

    return (attn_output, None, past_key_value), hiddens, self.layer_idx

@dataclass
class LLMWithGrabHeadHiddens(LLMBase):
    """
    Inherits from LLMBase. 
    Added the ability to extract hidden states from the heads of the LLM.
    """

    head_hiddens_grabber: GrabHeadHiddens = GrabHeadHiddens()

    def _wrap_attention(self):
        model_id = self.get_model_id()
        if "mistral" in model_id.lower():
            modeling_mistral.MistralSdpaAttention.forward = self.head_hiddens_grabber.grab_analysis_sites(
                mistral_attn_forward
                )
        elif "llama" in model_id.lower():
            modeling_llama.LlamaSdpaAttention.forward = self.head_hiddens_grabber.grab_analysis_sites(
                llama_attn_forward
                )
        elif "qwen" in model_id.lower():
            modeling_qwen2.Qwen2SdpaAttention.forward = self.head_hiddens_grabber.grab_analysis_sites(
                qwen_2_attn_forward
                )
        else:
            raise ValueError(f"Unsupported model: {model_id}")

    def _unwrap_attention(self):
        model_id = self.get_model_id()
        if "mistral" in model_id:
            modeling_mistral.MistralSdpaAttention.forward = mistral_attn_forward
        elif "llama" in model_id:
            modeling_llama.LlamaSdpaAttention.forward = llama_attn_forward
        elif "qwen" in model_id.lower():
            modeling_qwen2.Qwen2SdpaAttention.forward = qwen_2_attn_forward
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")


    def grab_analysis_heads(
        self,
        prompt,
        response,
        analysis_sites: list[tuple[int, int]],
        save_device: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:

        self.head_hiddens_grabber.reset()
        self.head_hiddens_grabber.set_analysis_sites(analysis_sites)
        setattr(self.head_hiddens_grabber, "save_device", save_device)

        if (self.llm is None) or (self.tokenizer is None):
            self.llm, self.tokenizer = self.instantiate_llm()

        self._wrap_attention()

        X = pd.DataFrame({"prompt": [prompt], "response": [response]})
        _, prompt_ids, answer_ids = next(self.generate_llm_outputs(X, output_hidden_states=False, output_attentions=False))
        len_prompt = len(prompt_ids[0])

        head_hiddens = torch.cat(self.head_hiddens_grabber.get_ordered_analysis_sites(), dim=0) #(len(analysis_sites), P + R, E)
        hiddens_prompt = head_hiddens[:, :len_prompt] #(len(analysis_sites), P, E)
        hiddens_answer = head_hiddens[:, len_prompt:] #(len(analysis_sites), R, E)
        self.head_hiddens_grabber.reset()

        self._unwrap_attention()
        
        return hiddens_prompt, hiddens_answer