from typing import Tuple, Callable
from ..common.utils import TransformedSample
from ..detectors import DiscrepancyBasedDetector
import torch

def fully_supervised(
    llm: DiscrepancyBasedDetector, 
    x_transformed: TransformedSample
) -> Tuple[torch.Tensor, torch.Tensor]:
    prompt_hidden_states = x_transformed["prompt_hidden_states"]
    response_hidden_states = x_transformed["response_hidden_states"]
    return {"prompt_hidden_states": prompt_hidden_states, "response_hidden_states": response_hidden_states}



SAMPLE_PROCESSING_STRATEGIES = {
    'fully_supervised': fully_supervised,
}

def get_sample_processing_strategy(strategy: str) -> Callable:
    if strategy not in SAMPLE_PROCESSING_STRATEGIES:
        error_message = (
            f"Unsupported sample processing strategy: {strategy}.\n",
            f"Available strategites: {list(SAMPLE_PROCESSING_STRATEGIES.keys())}"
        )
        raise ValueError(error_message)
    else: 
        return SAMPLE_PROCESSING_STRATEGIES[strategy]