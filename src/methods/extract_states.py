"""Module with tools for extraction of internal states of LLM."""

from typing import Optional

import pandas as pd
import torch
from tqdm import tqdm
from .caching_utils import cache_result, get_sample_cache_name
from .llm_base import LLMBase
from .grab_head_hiddens import LLMWithGrabHeadHiddens

@cache_result(cache_dir="cache/hiddens", message="Get hidden states")
def get_sample_hidden_states(
    prompt: str,
    response: str,
    analysis_sites: list[int],
    model: LLMBase | LLMWithGrabHeadHiddens,
    hash: Optional[str] = None,
    cache_name: Optional[str] = None,
    verbose: Optional[bool] = False,
    do_caching_process: Optional[bool] = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    This function generates hidden states from a specified LLM layer.
    The results are cached for faster retrieval.

    Args:
        prompt (str): LLM prompt.
        response (str): LLM response.
        analysis_sites (list[int]): List of multi-head attention layer indexes from which hidden states must be extracted.
                        
        model (LLMBase | LLMWithGrabHeadHiddens): An instance of the LLMBase or LLMWithGrabHeadHiddens class to generate the model's outputs.
        hash (Optional[str], optional): Unique hash to identify cache results. Defaults to None.
        cache_name (Optional[str], optional): Custom cache file name. Defaults to None.
        cache_dir (Optional[str], optional): Directory to store cache results. Defaults to None.
        verbose (bool): Flag indicating whether to display messages with information about cache loading. Default to False.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple of hidden state tensors extracted from the specified heads.

    """
    X = pd.DataFrame({"prompt": [prompt], "response": [response]})
    output, _, answer_ids = next(
        model.generate_llm_outputs(X, output_hidden_states=True, output_attentions=False)
    )
    len_answer = len(answer_ids[0])

    hiddens_list = []
    for layer_idx in analysis_sites:
        hiddens_list.append(output["hidden_states"][layer_idx + 1])
    hiddens = torch.cat(hiddens_list, dim=0) #(len(analysis_sites), P + R, E)
    hiddens = hiddens.detach().cpu()

    hiddens_prompt = hiddens[:, :-len_answer] #(len(analysis_sites), P, E)
    hiddens_answer = hiddens[:, -len_answer:] #(len(analysis_sites), R, E)
    return hiddens_prompt, hiddens_answer

def get_dataframe_hiddens(
    X: pd.DataFrame,
    analysis_sites: list[int],
    model: LLMBase | LLMWithGrabHeadHiddens,
    verbose: Optional[bool] = False,
    tqdm_disable: Optional[bool] = False,
    do_caching_process: Optional[bool] = True
) -> list[tuple[torch.Tensor, torch.Tensor]]:

    hiddens = []
    for i in tqdm(range(len(X)), disable=tqdm_disable, desc="Layers hiddens extracting"):
        prompt = X["prompt"].iloc[i]
        response = X["response"].iloc[i]
        cache_name = get_sample_cache_name(
            prompt=prompt,
            response=response,
            model_name=model.model_name,
            analysis_sites=analysis_sites
        )
        hiddens_sample = get_sample_hidden_states(
            prompt=prompt,
            response=response,
            analysis_sites=analysis_sites,
            model=model,
            cache_name=cache_name,
            verbose=verbose,
            do_caching_process=do_caching_process
        )
        hiddens.append(hiddens_sample)
    return hiddens

@cache_result(cache_dir="cache/hiddens", message="Get hidden states")
def get_hidden_states(
    X: pd.DataFrame,
    layer: int,
    model: LLMBase,
    hash: Optional[str] = None,
    cache_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> list[torch.Tensor]:
    """Retrieve the hidden states from the specified layer of the model for each input in the DataFrame.

    This function generates hidden states from a specified LLM layer for each input row in the DataFrame.
    The results are cached for faster retrieval on subsequent runs.

    Args:
        X (pd.DataFrame): DataFrame containing input data with text prompts.
        layer (int): The specific layer of the LLM from which to extract hidden states.
        model (LLMBase): An instance of the LLMBase class to generate the model's outputs.
        hash (Optional[str], optional): Unique hash to identify cache results. Defaults to None.
        cache_name (Optional[str], optional): Custom cache file name. Defaults to None.
        cache_dir (Optional[str], optional): Directory to store cache results. Defaults to None.

    Returns:
        list[torch.Tensor]: A list of hidden state tensors extracted from the specified layer.

    """
    hiddens_list = []

    for output, _, answer_ids in model.generate_llm_outputs(
        X, output_hidden_states=True, output_attentions=False
    ):
        len_answer = len(answer_ids[0])
        hiddens_list.append(output["hidden_states"][layer][0, -len_answer:].cpu())

    return hiddens_list




@cache_result(cache_dir="cache/attention_maps", message="Get attention maps")
def get_attention_maps(
    X: pd.DataFrame,
    layer: int,
    model: LLMBase,
    hash: Optional[str] = None,
    cache_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> list[torch.Tensor]:
    """Retrieve the attention maps from the specified layer of the model for each input in the DataFrame.

    This function generates attention maps from a specified LLM layer for each input row in the DataFrame.
    The results are cached for faster retrieval on subsequent runs.

    Args:
        X (pd.DataFrame): DataFrame containing input data with text prompts.
        layer (int): The specific layer of the LLM from which to extract attention maps.
        model (LLMBase): An instance of the LLMBase class to generate the model's outputs.
        hash (Optional[str], optional): Unique hash to identify cache results. Defaults to None.
        cache_name (Optional[str], optional): Custom cache file name. Defaults to None.
        cache_dir (Optional[str], optional): Directory to store cache results. Defaults to None.

    Returns:
        list[torch.Tensor]: A list of attention map tensors extracted from the specified layer.

    """
    attention_maps_list = []
    for output, _, _ in model.generate_llm_outputs(
        X, output_hidden_states=False, output_attentions=True
    ):
        all_layers_attention_maps = output["attentions"][layer].squeeze(0).cpu()
        attention_maps_list.append(all_layers_attention_maps)

    return attention_maps_list


@cache_result(cache_dir="cache/token_distribution", message="Get token distributions")
def get_token_distributions(
    X: pd.DataFrame,
    model: LLMBase,
    hash: Optional[str] = None,
    cache_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
    do_caching_process: bool = True
) -> list[torch.Tensor]:
    """Retrieve the distribution on each token of the model for each input in the DataFrame."""
    logits_list = []
    for output, prompt_ids, answer_ids in model.generate_llm_outputs(
        X, output_hidden_states=False, output_attentions=False
    ):
        len_answer = len(answer_ids[0])
        logits_list.append(output.logits[0, -len_answer:].cpu())

    return logits_list

@cache_result(cache_dir="cache/generated_responses", message="Get generated responses")
def get_generated_responses(
    X: pd.DataFrame,
    model: LLMBase,
    hash: Optional[str] = None,
    cache_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
):
    generated_responses = []
    for responses in tqdm(
        model.generate_llm_responses(X),
        total=len(X),
        desc="Generate responses"
    ):
        generated_responses.append(responses)

    return generated_responses

@cache_result(cache_dir="cache/head_hiddens", message="Get head hidden states")
def get_sample_head_hiddens(
    prompt: str,
    response: str,
    analysis_sites: list[tuple[int, int]],
    model: LLMWithGrabHeadHiddens,
    hash: Optional[str] = None,
    cache_name: Optional[str] = None,
    verbose: Optional[bool] = False,
    do_caching_process: Optional[bool] = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    This function generates hidden states from a specified LLM head.
    The results are cached for faster retrieval.

    Args:
        prompt (str): LLM prompt.
        response (str): LLM response.
        analysis_sites (list[tuple[int, int]]): List of pairs [layer index, head index] from which hidden states must be extracted.
        model (LLMWithGrabHeadHiddens): An instance of the LLMWithGrabHeadHiddens class to generate the model's outputs.
        hash (Optional[str], optional): Unique hash to identify cache results. Defaults to None.
        cache_name (Optional[str], optional): Custom cache file name. Defaults to None.
        cache_dir (Optional[str], optional): Directory to store cache results. Defaults to None.
        verbose (bool): Flag indicating whether to display messages with information about cache loading. Default to False.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple of hidden state tensors extracted from the specified heads.

    """
    hiddens_prompt, hiddens_answer = model.grab_analysis_heads(
        prompt=prompt,
        response=response,
        analysis_sites=analysis_sites,
    )
    hiddens_prompt = hiddens_prompt.detach().cpu()
    hiddens_answer = hiddens_answer.detach().cpu()
    return hiddens_prompt, hiddens_answer

def get_dataframe_head_hiddens(
    X: pd.DataFrame,
    analysis_sites: list[tuple[int, int]],
    model: LLMWithGrabHeadHiddens,
    verbose: Optional[bool] = False,
    do_caching_process: Optional[bool] = True,
    tqdm_disable=False
) -> list[tuple[torch.Tensor, torch.Tensor]]:

    head_hiddens = []
    for i in tqdm(range(len(X)), disable=tqdm_disable, desc="Head hiddens extracting"):
        prompt = X["prompt"].iloc[i]
        response = X["response"].iloc[i]
        cache_name = get_sample_cache_name(
            prompt=prompt,
            response=response,
            model_name=model.model_name,
            analysis_sites=analysis_sites
        )
        head_hiddens_sample = get_sample_head_hiddens(
            prompt=prompt,
            response=response,
            analysis_sites=analysis_sites,
            model=model,
            cache_name=cache_name,
            verbose=verbose,
            do_caching_process=do_caching_process
        )
        head_hiddens.append(head_hiddens_sample)
    return head_hiddens