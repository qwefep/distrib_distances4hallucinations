"""Interface for application of dimensionality reduction model."""

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import torch
from loguru import logger
from sklearn.decomposition import PCA


@dataclass
class DimensionalityReductionModel:
    """Class with sklearn like api for application of dimensionality reduction on tensors."""

    dim_reduction_method: Optional[Literal["PCA"]] = "PCA"
    hiddens_dim_reduction: int = 20
    topological_features_dim_reduction: int = 10

    def __post_init__(self):
        """Initialize sklearn dim reduction model."""
        if self.dim_reduction_method == "PCA":
            self.hiddens_model = PCA(n_components=self.hiddens_dim_reduction)
            self.topological_features_model = PCA(
                n_components=self.topological_features_dim_reduction
            )
        else:
            raise NotImplementedError("Only PCA is immplemented for now")

    def fit_and_transform(
        self, hiddens: list[torch.Tensor], topological_features: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Fit and apply dimensionality reduction for passed tensors."""
        logger.info(
            f"Fitting dimensionality reduction method {self.dim_reduction_method}"
        )

        self.fit_to_hiddens(hiddens)
        self.fit_to_topological_features(topological_features)
        logger.info("Applying dimensionality reduction.")
        return self.transform(hiddens, topological_features)

    def transform(
        self, hiddens: list[torch.Tensor], topological_features: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Apply dimensionality reduction."""
        # Replace NaNs in topological features
        cleaned_topological_features = []
        for top_features in topological_features:
            # Replace NaNs with zeros
            top_features = torch.nan_to_num(top_features)
            cleaned_topological_features.append(top_features)

        hiddens_transformed = self.apply_dim_reduction(hiddens, self.hiddens_model)
        top_features_transformed = self.apply_dim_reduction(
            cleaned_topological_features, self.topological_features_model
        )

        return hiddens_transformed, top_features_transformed


    def fit_to_hiddens(self, hiddens: list[torch.Tensor]) -> None:
        """Fit dimensionality reduction model to hidden state tensors.

        Args:
        ----
        hiddens : list[torch.Tensor]
            List of hidden state tensors, each of shape (num_tokens, emb_dimension).

        """
        # Flatten the list of hidden states into one matrix for PCA fitting
        flattened_hiddens = np.concatenate([h.numpy() for h in hiddens], axis=0)

        # Fit the PCA model on the concatenated hidden states
        self.hiddens_model.fit(flattened_hiddens)

    def fit_to_topological_features(
        self, topological_features: list[torch.Tensor]
    ) -> None:
        """Fit dimensionality reduction model to attention maps tensors."""
        # Prepare a list to store processed features
        features_list = []
        for top_features in topological_features:
            top_features_np = top_features.numpy()
            # Replace NaNs with zeros
            top_features_np = np.nan_to_num(top_features_np)
            features_list.append(top_features_np)

        # Concatenate the arrays
        flattened_top_features = np.vstack(features_list)
        self.topological_features_model.fit(flattened_top_features)


    def apply_dim_reduction(
        self, tensors: list[torch.Tensor], model: Any
    ) -> list[torch.Tensor]:
        """Apply dimensionality reduction for given list of torch tensors."""
        tensors_pca = []

        # Apply PCA to each hidden state tensor individually
        if tensors[0].ndimension() == 1:
            for tensor in tensors:
                tensor_np = tensor.unsqueeze(0).numpy()
                tensor_pca_np = model.transform(tensor_np)
                tensors_pca.append(torch.tensor(tensor_pca_np).squeeze(0))
        else:
            for tensor in tensors:
                tensor_np = tensor.numpy()
                tensor_pca_np = model.transform(
                    tensor_np
                )  # Shape: (num_tokens, reduced_dimension)
                tensors_pca.append(torch.tensor(tensor_pca_np))

        return tensors_pca
