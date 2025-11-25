import json
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain, product
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from loguru import logger
from sklearn.linear_model import LogisticRegression
from tqdm import trange
from transformers import AutoTokenizer

from ..caching_utils import get_dataframe_hash
from ..extract_states import get_attention_maps
from ..hallucination_detection_abc import HallucinationDetectionMethod
from ..llm_base import LLMBase
from .utils import (
    attn_mx_to_mtopdiv,
    load_from_cache,
    save_to_cache,
    transform_attention_scores_to_distances,
)

# logger.disable("src.methods.caching_utils")


@dataclass
class MTopDiv(HallucinationDetectionMethod):
    """A class to compute MTopDivergence between tokens of a prompt and a response.

    This class provides methods to calculate MTopDivergence (MTopDiv) for given text prompts and responses using
    pre-trained language models.

    Attributes
    ----------
    model_name : Literal["Llama-2-7b-chat-hf", "Mistral-7B-Instruct-v0.1"]
        The name of the pre-trained model to use for computing divergences. Choices are 'Llama-2-7b-chat-hf' or
        'Mistral-7B-Instruct-v0.1'.
    dtype : str
        The data type used for the LLM inference, e.g., 'float16', 'float32'. Determines the precision of computations.
    device : str
        The device to run the model on, such as 'cuda' for GPU or 'cpu' for CPU. Default is 'cuda'.
    cache_dir : str
        Directory to save or load precomputed MTopDiv data. If this directory does not exist, it will be created.
        Default is 'cache/mtopdiv'.

    mode : Literal["supervised", "unsupervised"]
        Specifies whether to evaluate the obtained results in a supervised or unsupervised mode.
    analysis_sites : list[tuple[int, int]]
        List of tuples representing pairs of (layer_index, head_index) that are of interest.
    zero_out : Literal["prompt", "response"]
        Determines whether to zero out distances between prompt tokens or response tokens.
    normalize_by_length : bool
        Indicates whether to divide the obtained MTopDiv values by the length of the response or prompt
        (depending on which is zeroed out). Default is `False`.

    """

    model_name: Literal["Llama-2-7b-chat-hf", "Mistral-7B-Instruct-v0.1"]
    dtype: str = "float16"
    device: str = "cuda"
    cache_dir: str = "cache/mtopdiv/ragtruth_qa"

    mode: Literal["supervised", "unsupervised"] = "supervised"
    analysis_sites: Literal["all"] | list[tuple[int, int]] = "all"
    zero_out: Literal["prompt", "response"] = "prompt"
    normalize_by_length: bool = True

    n_jobs: int = 16
    critical_size: int = 768
    n_layers: int = 32
    n_heads: int = 32

    def __post_init__(self):
        """Post initialization of the class."""
        if self.analysis_sites == "all":
            self.analysis_sites = product(range(self.n_layers), range(self.n_heads))

        self.analysis_sites = sorted(self.analysis_sites)
        self.clf = None
        self.cache_dir = (
            Path(self.cache_dir) / f"zero_out_{self.zero_out}" / self.model_name
        )

    def transform(self, X: pd.DataFrame) -> list[list[float]]:
        """Calculate MTopDiv for each entry in the DataFrame.

        Parameters
        ----------
        X : pd.DataFrame
            DataFrame containing 'prompt' and 'response' columns.

        Returns
        -------
        list
            List of MTopDiv values for each entry.

        """
        llm_model = LLMBase(self.model_name, self.dtype, self.device)
        llm_model.llm, llm_model.tokenizer = llm_model.instantiate_llm()

        mtopdiv_list = [
            self.calc_mtopdiv(X.iloc[i], llm=llm_model) for i in trange(len(X))
        ]
        return mtopdiv_list

    def fit(
        self,
        X_train: list[list[float]],
        y_train: list[int],
    ) -> "MTopDiv":
        """Train the logistic regression on the MTopDiv features for provided dataset.

        Parameters
        ----------
        X_train: list
            List containing the training data.
        y_train : list
            List containing the target labels.

        Returns
        -------
        self : MTopDiv
            Returns the instance of the class with the trained model.

        """
        if self.mode == "supervised":
            logger.info("Logreg fit.")
            X_train = np.array(X_train)
            self.clf = LogisticRegression().fit(X_train, y_train)

        return self

    def predict_score(self, X: list[list[float]]) -> np.ndarray[float]:
        """Perform inference.

        Parameters
        ----------
        X : list[list[float]]
            List of lists of MTopDiv values from fixed model heads for each sample in the dataset.

        Returns
        -------
        List[float]
            List of predicted probabilities for each input example.

        """
        X = np.array(X)

        if self.mode == "unsupervised":
            logger.info("Average MTopDiv is used as a hallucination score.")
            return np.abs(X).mean(axis=-1)

        logger.info("Logreg prediction.")
        probs = self.clf.predict_proba(X)[:, 1]

        return probs

    def calc_mtopdiv(self, sample: pd.Series, llm: LLMBase) -> list[list[float]]:
        """Calculate mtopdiv values for all analysis sites for the given sample."""
        sample_id = sample["id"]
        sample_hash = get_dataframe_hash(sample)
        cachefile_general_name = f"{self.model_name}_{sample_hash}"

        response_len = len(
            llm.tokenizer(
                sample["response"], add_special_tokens=False, return_tensors="pt"
            )[0]
        )
        filename = "layer_{}/head_{}/" + f"{sample_id}.json"

        load_all_from_file = all(
            (self.cache_dir / filename.format(i_layer, j_head)).exists()
            for i_layer, j_head in self.analysis_sites
        )

        if load_all_from_file:
            mtopdiv_list = [
                load_from_cache(self.cache_dir / filename.format(i_layer, j_head))
                for i_layer, j_head in self.analysis_sites
            ]
            return mtopdiv_list

        attention_maps = list(
            chain(
                *(
                    get_attention_maps(
                        pd.DataFrame([sample]),
                        layer=layer,
                        model=llm,
                        cache_name=cachefile_general_name + f"_layer_{layer}",
                    )
                    for layer in range(self.n_layers)
                )
            )
        )

        sample_size = attention_maps[0].shape[-1]
        n_jobs = self.n_jobs if sample_size <= self.critical_size else 8
        mtopdiv_list = self.load_or_compute_mtopdiv(
            attention_maps, response_len=response_len, filename=filename, n_jobs=n_jobs
        )
        return mtopdiv_list

    def load_or_compute_mtopdiv(
        self,
        attention_maps: list[torch.Tensor],
        response_len: Optional[int],
        filename: str,
        n_jobs: int,
    ) -> list[float]:
        """Either load or compute MTopDiv values given the attention maps."""
        mtopdiv_array = np.empty(len(self.analysis_sites), dtype=object)
        mtopdiv_array[:] = -1

        mtopdiv_array, missing_positions = (
            self._fill_array_and_identify_missing_positions(mtopdiv_array, filename)
        )
        missing_values = self._compute_missing_values(
            attention_maps, response_len, filename, missing_positions, n_jobs
        )
        mtopdiv_array[mtopdiv_array == -1] = np.concatenate(missing_values)

        return list(mtopdiv_array)

    def _fill_array_and_identify_missing_positions(
        self, mtopdiv_array: np.ndarray, filename: str
    ) -> tuple[np.ndarray, dict]:
        """Fill the array with the values from cache and identify positions that need to be computed."""
        missing_positions = defaultdict(list)

        for i, (i_layer, j_head) in enumerate(self.analysis_sites):
            data_path = self.cache_dir / filename.format(i_layer, j_head)
            if data_path.exists():
                mtopdiv = load_from_cache(data_path)
                mtopdiv_array[i] = mtopdiv
            else:
                missing_positions[i_layer].append(j_head)

        return mtopdiv_array, missing_positions

    def _compute_missing_values(
        self,
        attention_maps: list[torch.Tensor],
        response_len: Optional[int],
        filename: str,
        missing_positions: dict[int, int],
        n_jobs: int,
    ) -> list[list[float]]:
        """Compute missing values and save them to cache."""
        layers = list(missing_positions.keys())

        missing_values = []
        for layer in sorted(layers):
            torch.cuda.empty_cache()

            heads = missing_positions[layer]
            heads = torch.tensor(heads).to(self.device)
            attn_mxs_tmp = torch.index_select(
                attention_maps[layer].to(self.device), 0, heads
            )
            distance_mxs = transform_attention_scores_to_distances(
                attn_mxs_tmp, self.zero_out, response_len
            )
            barcodes, mtopdiv_parallel = zip(
                *Parallel(n_jobs=n_jobs)(
                    delayed(attn_mx_to_mtopdiv)(distance_mx)
                    for distance_mx in distance_mxs
                )
            )
            missing_values.append(mtopdiv_parallel)
            for i, head in enumerate(heads):
                data_path = self.cache_dir / filename.format(layer, head)
                save_to_cache(
                    barcodes[i], float(mtopdiv_parallel[i]), response_len, data_path
                )
        return missing_values
