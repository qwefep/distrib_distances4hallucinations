import typing as tp
from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger
from numpy import ndarray
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from src.methods.caching_utils import cache_result, get_dataframe_hash

from .dataset_abc import HallucinationDetectionDataset


@dataclass
class SNLI(HallucinationDetectionDataset):
    """A class to process and manage SNLI dataset."""

    model_name: tp.Literal[
        "Mistral-7B-Instruct-v0.1",
        "Llama-2-7b-chat-hf",
        "Llama-2-13b-chat-hf",
        "Llama-3.1-8B-Instruct",
        "Meta-Llama-3-8B-Instruct",
    ]
    source_dir: str = "data/raw/snli"
    split: tp.Literal["original", "no_single_train"] = "no_single_train"
    test_size: float = 0.25
    random_state: int = 42
    mode: tp.Literal["neutral=contradiction", "neutral=entailment"] = "neutral=contradiction"

    def split_data(self, df: pd.DataFrame) -> tuple[np.ndarray[int], np.ndarray[int]]:
        """Split."""

        if self.split == "train_test_split":
            indices = np.arange(len(df))  # Create an array of integer indices
            train_indices, test_indices = train_test_split(
                indices, test_size=self.test_size, random_state=self.random_state
            )
            return train_indices, test_indices

        elif self.split == "original":
            train_indices = np.where(df["split"] == "train")[0]
            test_indices = np.where(df["split"] == "test")[0]
            return train_indices, test_indices

        elif self.split == "no_single_train":
            indices = np.arange(len(df))  # Create an array of integer indices
            train_indices, test_indices = None, indices
            return train_indices, test_indices

    def load_data(self) -> pd.DataFrame:
        if self.split == "no_single_train":
            return pd.read_parquet(f"{self.source_dir}/test.parquet")

    def label_preprocess(self, df):
        if self.mode == "neutral=contradiction":
            df.loc[df["label"] == 2, "label"] = 1
        elif self.mode == "neutral=entailment":
            df.loc[df["label"] == 1, "label"] = 0
            df.loc[df["label"] == 2, "label"] = 1

    def spec_token(self):
        if self.model_name in ["Mistral-7B-Instruct-v0.1", "Llama-2-7b-chat-hf", "Llama-2-13b-chat-hf"]:
            return "<s>"
        if self.model_name == "Llama-3.1-8B-Instruct":
            return "<|begin_of_text|>"
        else:
            raise NotImplementedError(
                f"This model is not supported yet: {self.model_name}"
            )
    def process(self) -> tuple[pd.DataFrame, pd.Series, ndarray, ndarray | None]:
        df = self.load_data()
        # add dataset name
        df["name"] = "snli"
        df = df.query("label != -1").copy()
        self.label_preprocess(df)
        df.rename(columns={"premise": "prompt", "hypothesis": "response"}, inplace=True)
        spec_token = self.spec_token()
        df["prompt"] = df["prompt"].apply(lambda x: f"{spec_token}{x}")
            
        # logger.debug(df.columns)
        df["id"] = df.index
        train_indices, test_indices = self.split_data(df)

        return (
            pd.DataFrame(df[["id", "prompt", "response", "name"]]),
            df["label"].astype(int).values,
            train_indices,
            test_indices,
        )
