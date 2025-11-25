from typing import TypedDict
import torch

class TransformedSample(TypedDict):
    """An instance transformed the prompt and response pair. Needed to specify the return types 
    of the discrepancy based class methods.

    Parameters
    ----------
    prompt: Optional[str]
        Prompt. May be useful for future methods. Default is None.
    response: Optional[str]
        Response. May be useful for future methods. Default is None.
    prompt_hidden_states: torch.Tensor
        Hiddens states of prompt tokens. Tensor of shape (N_SITES, PROMPT_LEN, EMBEDDING_DIM).
    response_hidden_states: torch.Tensor
        Hiddens states of response tokens. Tensor of shape (N_SITES, RESPONSE_LEN, EMBEDDING_DIM).
    """

    prompt: str = None
    response: str = None
    prompt_hidden_states: torch.Tensor
    response_hidden_states: torch.Tensor