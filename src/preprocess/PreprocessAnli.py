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
class ANLI(HallucinationDetectionDataset):
    """A class to process and manage ANLI dataset."""

    model_name: tp.Literal[
        "Mistral-7B-Instruct-v0.1",
        "Llama-2-7b-chat-hf",
        "Llama-2-13b-chat-hf",
        "Llama-3.1-8B-Instruct",
        "Meta-Llama-3-8B-Instruct",
    ]
    source_dir: str = "data/raw/anli"
    round: tp.Literal[1, 2, 3] = 3
    mode: tp.Literal["neutral=contradiction", "neutral=entailment"] = "neutral=contradiction"
    n_unique_premise_train: tp.Optional[int] = -1
    n_unique_premise_val: tp.Optional[int] = -1
    seed: tp.Optional[int] = 42
    def __post_init__(self):
        self.source_dir = f"{self.source_dir}/r{self.round}"
        
    def split_data(self, df: pd.DataFrame) -> tuple[np.ndarray[int], np.ndarray[int]]:
        """Split."""

        train_indices = np.where(df["split"] == "train")[0]
        test_indices = np.where(df["split"] == "test")[0]
        val_indices = np.where(df["split"] == "val")[0]
        return train_indices, val_indices, test_indices
    
    def _subsample(self, data: pd.DataFrame, n_premises: int):
        n_unique_premises = data["premise"].nunique()
        if (n_premises == -1) or (n_premises > n_unique_premises):
            n_premises = n_unique_premises

        logger.info(
            f"Sampling {n_premises} premises from {n_unique_premises} premises."
        )
        sampled_premises = data.drop_duplicates("premise")\
            .sample(
                n=n_premises,
                replace=False,
                random_state=self.seed
            )["premise"].values
        return data.query("premise.isin(@sampled_premises)").copy()
    
    def load_data(self) -> pd.DataFrame:
        train = self._subsample(
            pd.read_parquet(f"{self.source_dir}/train.parquet"),
            self.n_unique_premise_train
        )
        train["split"] = "train"
        val = self._subsample(
            pd.read_parquet(f"{self.source_dir}/validation.parquet"),
            self.n_unique_premise_val
        )
        val["split"] = "val"
        test = pd.read_parquet(f"{self.source_dir}/test.parquet")
        test["split"] = "test"
        return pd.concat([train, val, test])
            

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
        df["name"] = "anli"
        df = df.query("label != -1").copy()
        self.label_preprocess(df)
        df.rename(columns={"premise": "prompt", "hypothesis": "response"}, inplace=True)
        spec_token = self.spec_token()
        df["prompt"] = df["prompt"].apply(lambda x: f"{spec_token}{x}")
            
        # logger.debug(df.columns)
        df["id"] = df.index
        train_indices, val_indices, test_indices = self.split_data(df)

        return (
            df[["id", "prompt", "response", "name"]].copy(),
            df["label"].astype(int).values,
            train_indices,
            val_indices,
            test_indices,
        )
