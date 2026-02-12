
import os
from typing import List, Optional, Dict, Tuple, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from loguru import logger
from huggingface_hub import login
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from dotenv import load_dotenv
load_dotenv("../../../.env")

from ..caching_utils import cache_result, get_dataframe_hash
from ..hallucination_detection_abc import HallucinationDetectionMethod

import warnings

class DebertaMNLIProbs:
    """
      0 -> contradiction
      1 -> neutral
      2 -> entailment
    """

    def __init__(self, device: Optional[str] = "cpu", model_id: str = "microsoft/deberta-v2-xlarge-mnli", dtype: Optional[torch.dtype] = None):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        if dtype is not None:
            self.model = self.model.to(dtype=dtype)
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def probs_batch(
        self,
        premises: Sequence[str],
        hypotheses: Sequence[str],
        batch_size: int = 16,
        max_length: Optional[int] = None,
    ) -> np.ndarray:
        """
        Returns probabilities for a batch of (premise, hypothesis) pairs.
        Shape: [B, 3]
        """
        assert len(premises) == len(hypotheses)
        if len(premises) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        outs: List[np.ndarray] = []
        for i in range(0, len(premises), batch_size):
            p = premises[i : i + batch_size]
            h = hypotheses[i : i + batch_size]
            inputs = self.tokenizer(
                list(p),
                list(h),
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=max_length,
            ).to(self.device)
            logits = self.model(**inputs).logits
            probs = F.softmax(logits, dim=-1).detach().float().cpu().numpy()
            outs.append(probs)
        return np.concatenate(outs, axis=0)

    @torch.inference_mode()
    def probs(self, premise: str, hypothesis: str) -> np.ndarray:
        return self.probs_batch([premise], [hypothesis], batch_size=1)[0]


class SemanticDensityFast(HallucinationDetectionMethod):

    def __init__(
        self,
        model_name: str,
        nli_model_id: str = "microsoft/deberta-v2-xlarge-mnli",
        num_references: int = 6,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        diversity_penalty: float = 0.3,
        bidirectional_nli: bool = True,
        return_hallucination_score: bool = True,
        device: Optional[str] = "cpu",
        dtype: str = "float16",

        llm_gen_batch_size: int = 1,
        llm_likelihood_batch_size: int = 8,
        nli_batch_size: int = 16,
        max_nli_length: Optional[int] = None,
    ):
        self.model_name = model_name
        self.nli_model_id = nli_model_id
        self.num_references = int(num_references)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.diversity_penalty = float(diversity_penalty)
        self.bidirectional_nli = bool(bidirectional_nli)
        self.return_hallucination_score = bool(return_hallucination_score)

        self.device = device
        self.dtype_str = dtype
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

        self.llm_gen_batch_size = int(llm_gen_batch_size)
        self.llm_likelihood_batch_size = int(llm_likelihood_batch_size)
        self.nli_batch_size = int(nli_batch_size)
        self.max_nli_length = max_nli_length

        self.best_thr: Optional[float] = None

        self.model_id = self.get_model_id()

        self._llm_tokenizer: Optional[AutoTokenizer] = None
        self._llm: Optional[AutoModelForCausalLM] = None
        self._nli: Optional[DebertaMNLIProbs] = None

        torch.set_grad_enabled(False)

    def get_model_id(self) -> str:
        if self.model_name == "Llama-2-7b-chat-hf":
            return "meta-llama/Llama-2-7b-chat-hf"
        if self.model_name == "Mistral-7B-Instruct-v0.1":
            return "mistralai/Mistral-7B-Instruct-v0.1"
        if self.model_name == "Llama-3.1-8B-Instruct":
            return "meta-llama/Llama-3.1-8B-Instruct"
        if self.model_name == "Llama-2-13b-chat-hf":
            return "meta-llama/Llama-2-13b-chat-hf"
        if self.model_name == "Qwen2.5-7B-Instruct":
            return "Qwen/Qwen2.5-7B-Instruct"
        raise ValueError(f"Unsupported model: {self.model_name}")

    def transform(self, X: pd.DataFrame) -> List[Dict[str, str]]:
        return [{"prompt": p, "response": r} for p, r in zip(X["prompt"].tolist(), X["response"].tolist())]
    
    def predict_score(self, X: List[Dict[str, str]]) -> np.ndarray:
        """
        If you have many samples, this will batch LLM generation over prompts
        (still using diverse beam search exactly as before).
        Likelihood & NLI are batched per-sample.
        """
        scores: List[float] = []
        
        # simple batching over prompts for reference generation
        # bs = max(1, self.llm_gen_batch_size )
        bs = 1
        for i in tqdm(range(0, len(X)), total=len(X), desc="Processing samples"):
            s = X[i]
            data_hash = get_dataframe_hash(
                pd.DataFrame({"prompt": [s["prompt"]], "response": [s["response"]]})
            )
            cachefile_general_name = f"{self.model_name}_{data_hash}"
            scores_ = self._scores(
                s,
                cache_name=cachefile_general_name + "_semantic_density.joblib",
                verbose=False
            )
            scores.extend(scores_)
        return np.asarray(scores, dtype=float)
    
    @cache_result(cache_dir="cache/semantic_density", message="Get semantic density")
    def _scores(self, s):
        prompts = [s["prompt"]]
        y_stars = [s["response"]]
        scores = []
        refs_per_prompt = self._generate_reference_responses_batch(prompts)

        for prompt, y_star, refs in zip(prompts, y_stars, refs_per_prompt):
            sd = self._semantic_density_given_refs(prompt, y_star, refs)
            score = 1.0 - sd if self.return_hallucination_score else sd
            scores.append(float(score))
        return scores

    def _ensure_llm(self):
        if self._llm is not None and self._llm_tokenizer is not None:
            return

        login(os.getenv("HUGGING_FACE_API_KEY"))

        logger.info(f"Loading LLM: {self.model_id}")
        tok = AutoTokenizer.from_pretrained(self.model_id)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            device_map=self.device
        )
        model.eval()

        self._llm_tokenizer = tok
        self._llm = model

    def _ensure_nli(self):
        if self._nli is not None:
            return
        self._nli = DebertaMNLIProbs(
            device=self.device,
            model_id=self.nli_model_id,
            dtype=self.dtype
        )
        logger.info(f"Loaded NLI model for SemanticDensity: {self.nli_model_id}")

    @torch.inference_mode()
    def _generate_reference_responses_batch(self, prompts: Sequence[str]) -> List[List[str]]:
        """
        Batched diverse beam search over multiple prompts.
        Returns List[List[str]] with length == len(prompts).
        """
        self._ensure_llm()
        assert self._llm is not None and self._llm_tokenizer is not None
        tok = self._llm_tokenizer
        model = self._llm

        M = int(self.num_references)
        if len(prompts) == 0:
            return []

        inputs = tok(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(model.device)

        gen = model.generate(
            **inputs,
            max_new_tokens=int(self.max_new_tokens),
            num_beams=M,
            num_beam_groups=M,
            num_return_sequences=M,
            diversity_penalty=float(self.diversity_penalty),
            do_sample=False,
            early_stopping=True,
            pad_token_id=tok.eos_token_id,
        )

        # HF returns [batch*M, T] when num_return_sequences=M
        input_lens = inputs["attention_mask"].sum(dim=1).tolist()  # true lengths
        out: List[List[str]] = [[] for _ in range(len(prompts))]
        # group sequences by prompt index
        for b in range(len(prompts)):
            start = b * M
            end = (b + 1) * M
            seqs = gen[start:end]
            # decode only the generated continuation (per-sample input length)
            for seq in seqs:
                cont = seq[int(input_lens[b]) :]
                text = tok.decode(cont, skip_special_tokens=True).strip()
                if text:
                    out[b].append(text)

            seen = set()
            uniq = []
            for t in out[b]:
                if t not in seen:
                    uniq.append(t)
                    seen.add(t)
            out[b] = uniq[:M]

        return out

    @torch.inference_mode()
    def _generate_reference_responses(self, prompt: str) -> List[str]:
        return self._generate_reference_responses_batch([prompt])[0]

    @torch.inference_mode()
    def _length_normalized_probs_batch(self, prompt: str, responses: Sequence[str]) -> np.ndarray:
        """
        Compute length-normalized probabilities for multiple responses in one (or a few) forward passes.
        Returns array shape [len(responses)].

        IMPORTANT: Uses token-level average log-prob on response tokens only (as in original code).
        """
        self._ensure_llm()
        assert self._llm is not None and self._llm_tokenizer is not None
        tok = self._llm_tokenizer
        model = self._llm

        if len(responses) == 0:
            return np.zeros((0,), dtype=np.float32)

        # tokenize prompt ONCE
        prompt_ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids[0]
        prompt_len = int(prompt_ids.shape[0])

        # tokenize responses separately and concatenate ids (avoids re-tokenizing prompt N times)
        resp_ids_list = [tok(r, return_tensors="pt", add_special_tokens=False).input_ids[0] for r in responses]

        # build full sequences
        full_ids_list = [torch.cat([prompt_ids, rids], dim=0) for rids in resp_ids_list]

        # process in batches (padding)
        out_probs: List[float] = []
        bs = max(1, self.llm_likelihood_batch_size)

        for i in range(0, len(full_ids_list), bs):
            chunk = full_ids_list[i : i + bs]
            max_len = max(int(t.shape[0]) for t in chunk)
            input_ids = torch.full((len(chunk), max_len), fill_value=tok.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)

            for j, ids in enumerate(chunk):
                L = int(ids.shape[0])
                input_ids[j, :L] = ids
                attention_mask[j, :L] = 1

            input_ids = input_ids.to(model.device)
            attention_mask = attention_mask.to(model.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = outputs.logits  # [B, T, V]

            # compute log-prob for response tokens only, per sequence
            logp = F.log_softmax(logits, dim=-1)

            for j, ids in enumerate(chunk):
                full_len = int(ids.shape[0])
                resp_len = full_len - prompt_len
                if resp_len <= 0:
                    out_probs.append(0.0)
                    continue

                lp = logp[j, prompt_len - 1 : full_len - 1, :]  # [resp_len, V]
                tgt = input_ids[j, prompt_len:full_len]          # [resp_len]
                token_lp = lp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)  # [resp_len]

                # length-normalized prob ~ exp(mean logp)
                mean_lp = token_lp.mean().item()
                out_probs.append(float(np.exp(mean_lp)))

        return np.asarray(out_probs, dtype=np.float32)

    @torch.inference_mode()
    def _length_normalized_prob(self, prompt: str, response: str) -> float:
        return float(self._length_normalized_probs_batch(prompt, [response])[0])

    @torch.inference_mode()
    def _kernels_via_nli_batch(self, prompt: str, y_star: str, y_is: Sequence[str]) -> np.ndarray:
        """
        Compute kernel K(y*, y_i | x) for all references y_i in a batch.
        Returns array shape [len(y_is)].
        """
        self._ensure_nli()
        assert self._nli is not None

        if len(y_is) == 0:
            return np.zeros((0,), dtype=np.float32)

        t1 = prompt + y_star
        t2s = [prompt + yi for yi in y_is]

        # forward direction: t1 as premise, t2 as hypothesis
        premises = [t1] * len(t2s)
        hypotheses = t2s
        p12 = self._nli.probs_batch(premises, hypotheses, batch_size=self.nli_batch_size, max_length=self.max_nli_length)
        pc = p12[:, 0].astype(np.float32)
        pn = p12[:, 1].astype(np.float32)

        if self.bidirectional_nli:
            p21 = self._nli.probs_batch(t2s, premises, batch_size=self.nli_batch_size, max_length=self.max_nli_length)
            pc = 0.5 * (pc + p21[:, 0].astype(np.float32))
            pn = 0.5 * (pn + p21[:, 1].astype(np.float32))

        expected_sq_dist = pc + 0.5 * pn
        k = 1.0 - expected_sq_dist
        return np.clip(k, 0.0, 1.0).astype(np.float32)

    @torch.inference_mode()
    def _kernel_via_nli(self, prompt: str, y_star: str, y_i: str) -> float:
        return float(self._kernels_via_nli_batch(prompt, y_star, [y_i])[0])

    @torch.inference_mode()
    def _semantic_density_given_refs(self, prompt: str, y_star: str, refs: Sequence[str]) -> float:
        if len(refs) == 0:
            return 0.0

        # weights w_i: batched likelihoods
        w = self._length_normalized_probs_batch(prompt, refs).astype(np.float64)
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

        # kernels K_i: batched NLI
        k = self._kernels_via_nli_batch(prompt, y_star, refs).astype(np.float64)

        denom = float(w.sum())
        if denom <= 0.0:
            return float(k.mean())

        return float((w * k).sum() / denom)

    def _semantic_density(self, prompt: str, y_star: str) -> float:
        refs = self._generate_reference_responses(prompt)
        return self._semantic_density_given_refs(prompt, y_star, refs)
