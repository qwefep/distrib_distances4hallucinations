import typing as tp
from dataclasses import dataclass  # noqa: D100

import numpy as np
import pandas as pd
import torch
from loguru import logger
from sklearn.linear_model import LogisticRegression

from ..hallucination_detection_abc import HallucinationDetectionMethod
from .hid_and_top_base import HiddenAndTopBase

T = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class HiddenAndTopSimple(HiddenAndTopBase, HallucinationDetectionMethod):
    """Class for training a simple linear probe on hidden states aggregated with topological features."""

    # method parameters
    aggregation: tp.Literal["min", "max", "mean", "last"] = "last"

    def __post_init__(self):
        """Post initialization."""
        super().__post_init__()
        self.logreg = LogisticRegression(penalty="l1", solver="liblinear", verbose=0)

    def aggregate(self, hiddens: list[torch.Tensor]) -> list[torch.Tensor]:
        """Aggregate hiddens from encoded prompt+answer."""
        if self.aggregation == "mean":
            return hiddens.mean(dim=0)
        if self.aggregation == "min":
            return hiddens.min(dim=0).values
        if self.aggregation == "max":
            return hiddens.max(dim=0).values
        if self.aggregation == "last":
            return hiddens[-1]

        raise ValueError(f"Unsupported aggregation method: {self.aggregation}")

    def fit(
        self,
        X_train: list[T],
        y_train: list[int],
        X_val: tp.Optional[list[T]] = None,
        y_val: tp.Optional[list[int]] = None,
    ) -> "HiddenAndTopSimple":
        """Trains the linear probe model on the provided dataset."""
        hiddens, topological_features, barcode_features = zip(*X_train)

        topological_features = [
            torch.cat((top_ft, barcode_ft), dim=0)
            for top_ft, barcode_ft in zip(topological_features, barcode_features)
        ]

        if self.dim_reduction_method:
            hiddens, topological_features = self.dim_reduction_model.fit_and_transform(
                hiddens, topological_features
            )

        # logger.info("Successfully loaded hiddens and topological features")

        targets = y_train

        hiddens_agg = []
        for h in hiddens:
            hiddens_agg.append(self.aggregate(h))

        top_fts = torch.stack(topological_features, dim=0).numpy()

        hiddens_agg = torch.stack(hiddens_agg, dim=0).numpy()

        self.logreg.fit(np.concatenate((hiddens_agg, top_fts), axis=1), targets)
        # self.logreg.fit(top_fts, targets)

        return self

    def predict_score(self, X: list[T]) -> np.ndarray[float]:
        """Predicts confidence scores using the trained linear probe model.

        Parameters
        ----------
        X : pd.DataFrame
            DataFrame containing the input data.

        Returns
        -------
        np.ndarray[float]
            array with predicted probabilities for each input example.

        """
        # logger.info("Starting evaluation process.")
        hiddens, topological_features, barcode_features = zip(*X)

        topological_features = [
            torch.cat((top_ft, barcode_ft), dim=0)
            for top_ft, barcode_ft in zip(topological_features, barcode_features)
        ]

        if self.dim_reduction_method:
            hiddens, topological_features = self.dim_reduction_model.transform(
                hiddens, topological_features
            )

        hiddens_agg = []
        for h in hiddens:
            hiddens_agg.append(self.aggregate(h))

        top_fts = torch.stack(topological_features, dim=0).numpy()
        hiddens_agg = torch.stack(hiddens_agg, dim=0).numpy()

        probs = self.logreg.predict_proba(
            np.concatenate((hiddens_agg, top_fts), axis=1)
        )[:, 1]
        # probs = self.logreg.predict_proba(
        #     top_fts
        # )[:, 1]

        return probs
