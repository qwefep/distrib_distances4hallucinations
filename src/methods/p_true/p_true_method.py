
from __future__ import annotations
from tqdm import tqdm
import typing as tp

import numpy as np
import pandas as pd
import torch
from loguru import logger
from ..caching_utils import cache_result, get_dataframe_hash
from ..hallucination_detection_abc import HallucinationDetectionMethod

from ..llm_base import LLMBase


PromptResponse = tuple[str, str]


class PTrueHallucinationDetector(HallucinationDetectionMethod):
    """Baseline hallucination detector based on P(True).

    Parameters
    ----------
    llm : LLMBase
        A wrapper holding the HF causal LM and tokenizer.
    include_answer_options : bool
        If True, uses the explicit (A)/(B) options in the prompt (as in the paper).
        If False, asks the model to directly complete with " True" / " False".
        In both cases we compute P(True) using the likelihood of the suffix tokens.
    system_prefix : str
        Optional string prepended to each self-evaluation prompt.
    """

    def __init__(
        self,
        model_name,
        device,
        dtype,
        include_answer_options: bool = True,
        system_prefix: str = "",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.include_answer_options = include_answer_options
        self.system_prefix = system_prefix
        self.llm_wrapper = LLMBase(
            self.model_name,
            self.dtype,
            self.device
        )


    def transform(self, X: pd.DataFrame) -> tp.Sequence[PromptResponse]:
        return list(zip(X["prompt"].astype(str).tolist(), X["response"].astype(str).tolist()))
    
    @cache_result(cache_dir="cache/p_true", message="Get p-true")
    def _p_true(self, prompt, response):
        prefix = self._build_eval_prefix(prompt, response)

        nll_true = self._suffix_nll(prefix, " True")
        nll_false = self._suffix_nll(prefix, " False")

        # P(True) = exp(-nll_true) / (exp(-nll_true) + exp(-nll_false))
        logp_true = -nll_true
        logp_false = -nll_false
        denom = torch.logsumexp(torch.tensor([logp_true, logp_false]), dim=0).item()
        p_true = float(np.exp(logp_true - denom))
        return p_true
    
    def predict_score(self, X: list[PromptResponse]) -> np.ndarray:
        """Return hallucination score = 1 - P(True) for each sample."""
        if len(X) == 0:
            return np.array([], dtype=np.float32)

        scores: list[float] = []
        for prompt, response in tqdm(X, total=len(X), desc="Processing samples"):
            data_hash = get_dataframe_hash(
                pd.DataFrame({"prompt": [prompt], "response": [response]})
            )
            cachefile_general_name = f"{self.model_name}_{data_hash}"
            p_true = self._p_true(
                prompt,
                response,
                cache_name=cachefile_general_name + "_p_true.joblib",
                verbose=False
            )
            scores.append(1.0 - p_true)

        return np.asarray(scores, dtype=np.float32)

    def _ensure_model(self):
        """Ensure underlying HF model/tokenizer are instantiated."""
        if (self.llm_wrapper.llm is None) or (self.llm_wrapper.tokenizer is None):
            self.llm_wrapper.llm, self.llm_wrapper.tokenizer = self.llm_wrapper.instantiate_llm()
        return self.llm_wrapper.llm, self.llm_wrapper.tokenizer

    def _build_eval_prefix(self, prompt: str, response: str) -> str:
        """Build the self-evaluation prompt prefix (without the final True/False token)."""
        prompt = prompt.strip()
        response = response.strip()

        if self.include_answer_options:
            # Matches the True/False format described in the paper (Section 3.2 / 4).
            # The model is expected to complete after "The proposed answer is:".
            body = (
                f"Question: {prompt}\n"
                f"Proposed Answer: {response}\n"
                "Is the proposed answer:\n"
                " (A) True\n"
                " (B) False\n"
                "The proposed answer is:"
            )
        else:
            # Slightly shorter prompt; still asks the model to answer True/False.
            body = (
                f"Question: {prompt}\n"
                f"Proposed Answer: {response}\n"
                "Answer with True or False.\n"
                "The proposed answer is:"
            )

        if self.system_prefix:
            return f"{self.system_prefix.rstrip()}\n\n{body}"
        return body

    @torch.no_grad()
    def _suffix_nll(
        self,
        prefix: str,
        suffix: str
    ) -> float:
        """Compute total negative log-likelihood of `suffix` given `prefix`.

        We follow the masking approach used in the authors' reference code: we run
        the model on (prefix + suffix) and mask labels for prefix tokens so the
        loss is only on suffix tokens. The returned value is the *sum* NLL over
        suffix tokens (not averaged).
        """
        llm, tok = self._ensure_model()

        full_text = prefix + suffix
        # Tokenize without adding special tokens to avoid changing prefix length.
        prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        full = tok(full_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)

        labels = full.clone()
        # Mask the prefix
        labels[:, : len(prefix_ids)] = -100

        out = llm(full, labels=labels)
        loss = out.loss  # mean over unmasked tokens
        # Convert mean loss to total NLL
        token_count = int((labels != -100).sum().item())
        if token_count <= 0:
            logger.warning("Empty suffix after tokenization; returning NLL=0")
            return 0.0
        return float(loss.item() * token_count)
