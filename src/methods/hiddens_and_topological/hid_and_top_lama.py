import logging
import typing as tp
from dataclasses import dataclass  # noqa: D100

import numpy as np
import pandas as pd
import torch
from lightautoml.automl.presets.tabular_presets import TabularAutoML

# from lightautoml.report.report_deco import ReportDeco
from lightautoml.tasks import Task
from loguru import logger

# from sklearn.linear_model import LogisticRegression
from ..hallucination_detection_abc import HallucinationDetectionMethod
from .hid_and_top_base import HiddenAndTopBase

T = list[tuple[torch.Tensor, torch.Tensor]]


optuna_logger = logging.getLogger("optuna")
optuna_logger.propagate = False
optuna_logger.disabled = True


@dataclass
class HiddenAndTopLama(HiddenAndTopBase, HallucinationDetectionMethod):
    """Class for training a simple linear probe on hidden states aggregated with topological features."""

    # method parameters
    features_to_use: tp.Literal[
        "hiddens", "hiddens+barcodes", "barcodes", "hiddens+barcodes+simple_top"
    ] = "hiddens"
    aggregation: tp.Literal["min", "max", "mean", "last"] = "last"

    def __post_init__(self):
        """Post initialization."""
        super().__post_init__()
        # self.logreg = LogisticRegression(penalty="l1", solver="liblinear", verbose=0)
        task = Task(
            name="binary",
            metric="auc",  # lambda y_true, y_pred: f1_score(y_true, (y_pred > 0.5)*1))
        )
        self.model = TabularAutoML(
            task=task,
            gpu_ids="0",
        )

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
    ) -> "HiddenAndTopLama":
        """Trains the linear probe model on the provided dataset."""
        # hiddens, topological_and_barcode_fts = zip(*X_train)
        # top_fts = torch.stack(topological_and_barcode_fts, dim=0).numpy()

        # topological_and_barcode_fts

        hiddens, topological_features, barcode_features = zip(*X_train)

        # if self.dim_reduction_method:
        #     hiddens, topological_features = self.dim_reduction_model.fit_and_transform(
        #         hiddens, topological_features
        #     )

        # logger.info("Successfully loaded hiddens and topological features")

        hiddens_agg = []
        for h in hiddens:
            hiddens_agg.append(self.aggregate(h))

        top_fts = torch.stack(topological_features, dim=0).numpy()
        barcode_fts = torch.stack(barcode_features, dim=0).numpy()

        hiddens_agg = torch.stack(hiddens_agg, dim=0).numpy()

        if self.features_to_use == "hiddens":
            features = hiddens_agg
        elif self.features_to_use == "hiddens+barcodes":
            features = np.concatenate((hiddens_agg, barcode_fts), axis=1)
        elif self.features_to_use == "hiddens+barcodes+simple_top":
            features = np.concatenate((hiddens_agg, barcode_fts, top_fts), axis=1)
        elif self.features_to_use == "barcodes":
            features = barcode_fts

        # features = np.concatenate((hiddens_agg, top_fts), axis=1)

        train_df = pd.DataFrame(
            features, columns=[f"feature_{i}" for i in range(features.shape[-1])]
        )
        train_df["labels"] = y_train

        self.model.fit_predict(train_df, roles={"target": "labels"}, verbose=0)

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
        hiddens, topological_features, barcode_features = zip(*X)

        # hiddens, topological_and_barcode_fts = zip(*X)
        # top_fts = torch.stack(topological_and_barcode_fts, dim=0).numpy()

        # logger.info("Successfully loaded hiddens and topological features")

        hiddens_agg = []
        for h in hiddens:
            hiddens_agg.append(self.aggregate(h))

        top_fts = torch.stack(topological_features, dim=0).numpy()
        barcode_fts = torch.stack(barcode_features, dim=0).numpy()

        hiddens_agg = torch.stack(hiddens_agg, dim=0).numpy()

        # features = np.concatenate((hiddens_agg, top_fts), axis=1)

        if self.features_to_use == "hiddens":
            features = hiddens_agg
        elif self.features_to_use == "hiddens+barcodes":
            features = np.concatenate((hiddens_agg, barcode_fts), axis=1)
        elif self.features_to_use == "hiddens+barcodes+simple_top":
            features = np.concatenate((hiddens_agg, barcode_fts, top_fts), axis=1)
        elif self.features_to_use == "barcodes":
            features = barcode_fts

        test_df = pd.DataFrame(
            features, columns=[f"feature_{i}" for i in range(features.shape[-1])]
        )
        # test_df['labels'] = test_labels

        probs = self.model.predict(test_df).data

        return probs
