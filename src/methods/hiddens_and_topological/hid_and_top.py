"""Module contains hallucination detection method based on aggregation of topological features extracted from attention map with hiddens."""  # noqa: W505

import os
import typing as tp
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from loguru import logger
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from ..hallucination_detection_abc import HallucinationDetectionMethod
from .probing_w_pooling.dataset import HiddenAndTopDataset
from .hid_and_top_base import HiddenAndTopBase
from .probing_w_pooling.module import HiddenAndTopLinearProbeModule
from .probing_w_pooling.training import train_model

T = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class HiddenAndTop(HiddenAndTopBase, HallucinationDetectionMethod):
    """Class for training a linear probe with pooling on hidden states aggregated with topological features."""

    # learning parameters
    lr: float = 1e-3
    batch_size: int = 16
    epochs: int = 10
    validation_size: float = 0.2
    model_save_path: str = "cache/models"

    def __post_init__(self):
        """Post initialization."""
        super().__post_init__()
        if self.dim_reduction_method:
            self.module = HiddenAndTopLinearProbeModule(
                embedding_dim=self.hiddens_dim_reduction,
                top_features_dim=self.topological_features_dim_reduction,
            )
        else:
            self.module = HiddenAndTopLinearProbeModule(
                embedding_dim=self.embedding_dim, top_features_dim=self.top_features_dim
            )

        os.makedirs(self.model_save_path, exist_ok=True)

    def fit(
        self,
        X_train: list[T],
        y_train: list[int],
        X_val: tp.Optional[list[T]] = None,
        y_val: tp.Optional[list[int]] = None,
    ) -> "HiddenAndTop":
        """Trains the linear probe model on the provided dataset."""
        # Extract hidden states and topological features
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

        (
            hiddens_train,
            hiddens_valid,
            top_fts_train,
            top_fts_valid,
            targets_train,
            targets_valid,
        ) = train_test_split(
            hiddens,
            topological_features,
            targets,
            test_size=self.validation_size,
            random_state=self.random_state,
        )

        train_ds = HiddenAndTopDataset(hiddens_train, top_fts_train, targets_train)
        valid_ds = HiddenAndTopDataset(hiddens_valid, top_fts_valid, targets_valid)

        train_dataloader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=train_ds.collate_fn,
        )
        valid_dataloader = DataLoader(
            valid_ds,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=valid_ds.collate_fn,
        )

        optimizer = torch.optim.Adam(self.module.parameters(), lr=self.lr)

        self.module, loss_history, accuracy_history = train_model(
            self.module,
            optimizer,
            {"Train": train_dataloader, "Valid": valid_dataloader},
            num_epochs=self.epochs,
            device=self.device,
            save_path=f"{self.model_save_path}/HiddenAndTopModel_{self.model_name}_{self.layer}.pth",
        )

        return self

    def predict_score(self, X: list[T]) -> np.ndarray[float]:
        """Predicts probabilities using the trained linear probe model.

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

        ds = HiddenAndTopDataset(
            hiddens, topological_features, torch.zeros(len(hiddens))
        )
        dataloader = DataLoader(
            ds, batch_size=self.batch_size, shuffle=False, collate_fn=ds.collate_fn
        )

        self.module.eval()
        probs = []

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["hidden"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                topological_features = batch["topological_features"].to(self.device)

                logits = self.module(
                    input_ids, topological_features, attention_mask=attention_mask
                )
                probs_cur = torch.softmax(logits, dim=-1)[:, 1]
                probs.extend(probs_cur.cpu().tolist())

        return np.array(probs)
