from dataclasses import dataclass  # noqa: D100
from typing import Literal, Optional

import pandas as pd
import torch

from ..caching_utils import get_dataframe_hash
from ..customtypes import ModelName
from ..extract_states import get_attention_maps, get_hidden_states
from ..llm_base import LLMBase
from .dimensionality_reduction import DimensionalityReductionModel
from .top_fts_evaluation.features_calculation import (
    extract_barcodes_features,
    extract_topological_features,
)


@dataclass
class HiddenAndTopBase:
    """Parent of the methods based on aggregation of topological features and hidden states of LLM."""

    # model parameters
    embedding_dim: int = 4096
    # top_features_dim: int = 14*32
    top_features_dim: int = 960 + 14 * 32
    layer: int = 16
    model_name: ModelName = "Llama-2-7b-chat-hf"
    dtype: str = "float16"
    # dimensionality reduction parameters
    dim_reduction_method: Optional[Literal["PCA"]] = None
    hiddens_dim_reduction: int = 20
    topological_features_dim_reduction: int = 10
    # Computing resources parameters
    num_workers: int = 4
    device: str = "cuda"
    random_state: int = 42

    def __post_init__(self):
        """Post initialization."""
        if self.dim_reduction_method:
            self.dim_reduction_model = DimensionalityReductionModel(
                self.dim_reduction_method,
                self.hiddens_dim_reduction,
                self.topological_features_dim_reduction,
            )

    def transform(self, X: pd.DataFrame) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Get hidden states and topological features for specified parameters in config."""
        llm_model = LLMBase(
            self.model_name, self.dtype, self.device
        )  # model is initialized in get_features method becauce it needs to be garbage collected after extracting internal states of llm to release memory and GIL

        data_hash = get_dataframe_hash(X)

        cachefile_generall_name = f"{self.model_name}_{data_hash}_{self.layer}"

        attention_maps_cache_name = cachefile_generall_name + "_attention_maps.joblib"

        attention_maps = get_attention_maps(
            X, self.layer, llm_model, cache_name=attention_maps_cache_name
        )

        del llm_model

        topological_features_cache_filename = (
            cachefile_generall_name + "_simple_top_features.joblib"
        )
        topological_features = extract_topological_features(
            attention_maps,
            num_workers=self.num_workers,
            cache_name=topological_features_cache_filename,
        )

        barcodes_cache_filename = cachefile_generall_name + "_barcodes_features.joblib"

        barcode_features = extract_barcodes_features(
            attention_maps,
            num_workers=self.num_workers,
            cache_name=barcodes_cache_filename,
        )

        del attention_maps
        llm_model = LLMBase(
            self.model_name, self.dtype, self.device
        )  # model is initialized in get_features method becauce it needs to be garbage collected after extracting internal states of llm to release memory and GIL

        hiddens_cache_name = cachefile_generall_name + "_hiddens.joblib"
        hiddens = get_hidden_states(
            X, self.layer, llm_model, cache_name=hiddens_cache_name
        )

        concatenated_features = [
            torch.cat((top_ft, barcode_ft), dim=0)
            for top_ft, barcode_ft in zip(topological_features, barcode_features)
        ]

        # concatenated_features = barcode_features

        # return list(zip(hiddens, concatenated_features))
        return list(zip(hiddens, topological_features, barcode_features))
