from typing import Dict, List, Literal, Optional, Tuple, Any
from ..common.utils import TransformedSample
import numpy as np
import pandas as pd
import torch
from torch import nn
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from tqdm import trange
from dataclasses import dataclass
from itertools import product
from ...hallucination_detection_abc import HallucinationDetectionMethod
from ...grab_head_hiddens import LLMWithGrabHeadHiddens
from ...extract_states import (
    get_sample_hidden_states, get_dataframe_hiddens,
    get_sample_head_hiddens, get_dataframe_head_hiddens
)

from ..common.discrepancy_estimate_methods.discrepancy_estimate_abc import DiscrepancyEstimator
from transformers import AutoConfig
from tqdm import tqdm
from ..fit_kernel.modules import module_registry
from ..fit_kernel.modules.module_abc import BaseEncoder
from comet_ml import Experiment
from omegaconf import ListConfig
from copy import deepcopy

@dataclass
class HeadPairs:
    pairs: List[Tuple[int, int]]

@dataclass
class Layers:
    layers: List[int]

@dataclass
class DiscrepancyBasedDetector(HallucinationDetectionMethod):
    """Class with the desired cost function, discrepancy estimate method, model and device.

    Parameters
    ----------
    cost_function: CostFunction
        An instance of the CostFunction class.
    discrepancy_estimate_method : DiscrepancyEstimator
        An instance of class DiscrepancyEstimator inheritor that implements the get_discrepancies method for calculating 
        the estimates of discrepancies between distributions.
    strategy : Literal["unsupervised", "supervised"]
        Strategy for training (default is "unsupervised").
    encoder_path: str, Optional
        Path to encoder checkpoint. The path to the encoder checkpoint. If None, then the encoder is not used.
        Default is None.
        
    sites_selection: bool, Optional
        Flag indicating whether to select sites from analysis sites(default is False).
        If True, then the maximum number of sites max_num_sites parameter must be specified 
        as additional attributes. In this case, for the most complete selection, 
        specify analysis_sites = "all", although this is not necessary.
    max_num_sites: int, Optional
        The maximum number of sites when selecting sites from those specified in analysis_sites. 
        Used and must be specified if the sites_selection = True flag is specified!
        The value -1 is equivalent to the value len(analysis_sites). Default is None.
    sites_selection_seed: int, Optional
        Random seed for train-val data split in sites selection algorithm. Should be specified if sites_selection = True.
        Default is 42.
    sites_selection_val_size: float, Optional
        Validation data size in sites selection algorithm. Default is 0.3
    sites_selection_mode: Literal["train-val", "val"]
        If "val", then sites are selected only on the validation dataset. If "train-val", then also using the train dataset.
        Default is "val".
    model_name : Literal["Llama-2-7b-chat-hf", "Mistral-7B-Instruct-v0.1"]
        Name of the model to use (default is "Llama-2-7b-chat-hf").
    analysis_sites : Literal["all"] | List[tuple[int, int]] | list[int]
        If List[tuple[int, int]] then list of tuples representing pairs of (layer_index, head_index)
        that are of interest. Default is "all", means all layers and heads.
        If List[tuple[int, int]] then list of multi-head attention layer indexes that are of interest.
    analysis_sites_batch_size: Optional[int]
        Batch size by analysis sites. If analysis_sites == "all_heads", there may not be enough GPU memory.
        Default is None, means that discrepancies will be calculated for all analysis sites at once.
    dtype : str
        The data type used for the LLM inference, e.g., 'float16', 'float32'. Determines the precision of computations.
    llm_inference_device : str, Optional
        Device to run the model on (default is "cpu").
    save_hidden_device: bool, Optional
        Keep the device in hidden states the same as in LLM. Default is False.
    verbose_caching_process: bool, Optional
        Should messages about caching processes be displayed. Default is False.
    do_caching_process: bool, Optional
        Should cached hiddens be saved and uploaded. Default is True.
    """
    discrepancy_estimate_method: DiscrepancyEstimator
    strategy: Literal["supervised", "unsupervised"] = "unsupervised"
    encoder_path: Optional[str] = None
    sites_selection: Optional[bool] = False
    max_num_sites: Optional[int] = None
    fixed_sites_size: bool = False
    sites_selection_seed: Optional[int] = 42
    sites_selection_val_size: Optional[float] = 0.3
    sites_selection_mode: Literal["train-val", "val"] = "val"
    model_name: Literal["Llama-2-7b-chat-hf", "Mistral-7B-Instruct-v0.1"] = "Llama-2-7b-chat-hf"
    analysis_sites: Any = "all_heads"
    analysis_sites_batch_size: Optional[int] = None 
    
    dtype: str = "bfloat16"
    llm_inference_device: str = "cpu"
    discrepancy_calculating_device: Optional[str] = None
    save_hidden_device: bool = False
    verbose_caching_process: bool = False
    do_caching_process: Optional[bool] = True
    tqdm_disable: bool = False
             
    def __post_init__(self):
        self.llm_model = LLMWithGrabHeadHiddens(self.model_name, self.dtype, self.llm_inference_device)
        if self.discrepancy_calculating_device is None:
            self.discrepancy_calculating_device = self.llm_inference_device
        self.n_layers, self.n_heads = self.get_n_layers_heads()

        self._validate_sites_selection()

        self.clf = None
        self.is_fitted = False
        self.sites_selection_is_fitted = False

        if self.encoder_path is not None:
            self.encoder = self.load_encoder(self.encoder_path)
            self.encoder.to(self.discrepancy_calculating_device)
        if not self.analysis_sites:
            raise ValueError(
                "analysis_sites must be specified (list[tuple[int, int]] for head hiddens or list[int] for layer hiddens)!"
            )
        if self.analysis_sites == "all_heads":
            self.analysis_sites = list(product(range(self.n_layers), range(self.n_heads)))
        elif self.analysis_sites == "all_layers":
            self.analysis_sites = list(range(self.n_layers))

        if isinstance(self.analysis_sites[0], ListConfig):
            self.analysis_sites = list(map(list, self.analysis_sites))
        self.analysis_sites = sorted(self.analysis_sites)
        self._passed_analysis_sites = deepcopy(self.analysis_sites) # Just for correct reset
        if self.analysis_sites_batch_size is None:
            self.analysis_sites_batch_size = len(self.analysis_sites)

        if isinstance(self.analysis_sites[0], (list, tuple)):
            self.analysis_sites = [(layer_idx, head_idx) for layer_idx, head_idx in self.analysis_sites]
            self.analysis_setting = "head"
        elif isinstance(self.analysis_sites[0], int):
            self.analysis_setting = "layer"
        else:
            raise ValueError(
                (f"Unsupported view for analysis_sites: {self.analysis_sites}."
                 "list[tuple[int, int]] for head hiddens or list[int] for layer hiddens")
            )

        self.fit_hyperparams_call_count = 0
        self.fit_call_count = 0


    def load_encoder(self, encoder_path: str) -> BaseEncoder:
        """Load encoder from checkpoint."""
        try:
            checkpoint = torch.load(encoder_path, map_location=self.discrepancy_calculating_device)
            class_name = checkpoint.get("class_name")
            
            #Use global registry
            encoder_class = module_registry.get_class(class_name)
            
            encoder = encoder_class.load_from_checkpoint(checkpoint, self.discrepancy_calculating_device)
            print(f"Loaded encoder: {class_name}")
            return encoder
        except Exception as e:
            print(f"Error loading encoder from {encoder_path}: {e}")
            raise

    def _validate_sites_selection(self):
        if self.sites_selection:
            if self.max_num_sites is None:
                raise ValueError(f"max_num_sites must be specified when sites_selection = True")

            self.max_num_sites = min(self.max_num_sites, len(self.analysis_sites))
            if (self.max_num_sites) == 0 or (self.max_num_sites < -1):
                raise ValueError(
                    ("max_num_sites must be greater than zero or have a value of -1, "
                     "which is equivalent to max_num_sites = len(analysis_sites).")
                )

    def get_n_layers_heads(self):
        model_id = self.llm_model.get_model_id()
        config = AutoConfig.from_pretrained(model_id)
        return config.num_hidden_layers, config.num_attention_heads

    def transform(
        self,
        X: pd.DataFrame,
        do_caching_process: Optional[bool] = None
    ) -> list[TransformedSample]:
        """Get hidden states and required features for specified parameters in config."""
        if do_caching_process is None:
            do_caching_process = self.do_caching_process

        if self.analysis_setting == "head":
            hiddens = get_dataframe_head_hiddens(
                X=X,
                analysis_sites=self.analysis_sites,
                model=self.llm_model,
                verbose=self.verbose_caching_process,
                do_caching_process=do_caching_process,
                tqdm_disable=self.tqdm_disable
            )
        elif self.analysis_setting == "layer":
            hiddens = get_dataframe_hiddens(
                X=X,
                analysis_sites=self.analysis_sites,
                model=self.llm_model,
                verbose=self.verbose_caching_process,
                do_caching_process=do_caching_process,
                tqdm_disable=self.tqdm_disable
            )

        if self.save_hidden_device:
            hiddens = [
                (
                    prompt_hidden_states.to(self.llm_inference_device), 
                    response_hidden_states.to(self.llm_inference_device)
                ) \
                for prompt_hidden_states, response_hidden_states in hiddens
            ]
        
        X_transformed = []
        for i in range(len(X)):
            prompt_hidden_states, response_hidden_states = hiddens[i]
            prompt = X.iloc[i]["prompt"]
            response = X.iloc[i]["response"]
            transformed_sample = TransformedSample(
                prompt_hidden_states=prompt_hidden_states,
                response_hidden_states=response_hidden_states,
                prompt=prompt,
                response=response
            )
            # if self.encoder_path is not None:
            #     transformed_sample = self.encoder\
            #         .per_sample_inference(
            #             transformed_sample.to(self.discrepancy_calculating_device)
            #         )
            X_transformed.append(transformed_sample)

        return X_transformed
    
    def calculate_discrepancies(
        self,
        X_transformed: list[TransformedSample],
        tqdm_disable: Optional[bool] = None
    ) -> torch.Tensor:
        """Calculation of discrepancies based on hidden states.

        Parameters
        ----------
        X_transformed: list[TransformedSample]
            Input data for calculation. A sequence of TransformedSample instances corresponding to prompts and responses.
            Only prompt_hidden_states and reponse_hidden_states with shapes prompt_hidden_states.shape = (H, P, E),
            response_hidden_states.shape = (H, R, E) are used. Here H = len(self.analysis_sites) is the number 
            of heads or layers used, P and R is the lengths of the sequences, E is the dimension of the hidden state.

        Returns
        -------
        torch.Tensor
        Estimates of discrepancies based on input samples. Tensor with shape (len(X_transformed), H).

        """
        if tqdm_disable is None:
            tqdm_disable = self.tqdm_disable

        total_discrepancies = []
        for sample in tqdm(X_transformed, disable=tqdm_disable, desc="Discrepancy calculating"):
            sample = sample.to_device(self.discrepancy_calculating_device)
            discrepancies = self.discrepancy_estimate_method.get_discrepancies(
                sample=sample,
                batch_size=self.analysis_sites_batch_size
            )
            total_discrepancies.append(discrepancies)
        return torch.vstack(total_discrepancies)
    
    def calculate_scores(
        self,
        X_transformed: list[TransformedSample],
        tqdm_disable: Optional[bool] = None
    ) -> torch.Tensor:

        scores = self.calculate_discrepancies(X_transformed, tqdm_disable)
        return scores

    def fit(
        self,
        X_train: list[TransformedSample],
        y_train: pd.Series,
        X_val: list[TransformedSample],
        y_val: pd.Series,
        experiment: Experiment = None,
        step: Optional[int] = None
    ) -> "DiscrepancyBasedDetector":
        """Fit the model with the given training data and labels.

        Parameters
        ----------
        X_train : list[TransformedSample]
            Input train data.
        y_train : list[int]
            Target train labels.
        X_val : list[TransformedSample]
            Input validation data.
        y_val : list[int]
            Target val labels.

        Returns
        -------
        DiscrepancyBasedDetector
            Fitted DiscrepancyBasedDetector.

        """
        self.fit_call_count += 1
        if self.sites_selection and self.sites_selection_mode == "train-val" and (not self.sites_selection_is_fitted):
            logger.info("Sites selection.")
            with torch.no_grad():
                scores_train = self.calculate_scores(X_train)
                scores_val = self.calculate_scores(X_val)
            top_sites, top_site_idxs = self.get_top_n_sites_by_roc_auc({
                "scores_train": scores_train,
                "scores_val": scores_val,
                "y_train": y_train,
                "y_val": y_val
            }, experiment=experiment, step=step)
            self.analysis_sites = top_sites
            self.idxs_selected_sites = top_site_idxs
            self.sites_selection_is_fitted = True
            logger.info(f"Final selected sites: {top_sites}. Putted into the self.analysis_sites atttribute.")
            if experiment is not None:
                experiment.log_parameter(f"selected sites ({step})", top_sites)
            X_train = [sample.slice(top_site_idxs) for sample in X_train]
            X_val = [sample.slice(top_site_idxs) for sample in X_val]
        return X_train, X_val

    def predict_score(
        self, 
        X_transformed: list[TransformedSample]
    ) -> np.ndarray[float]:
        """Predict scores based on the discrepancy estimating strategy.

        Parameters
        ----------
        X_transformed : list[TransformedSample]
            Input data for prediction. Collection of hidden states corresponding to prompts and responses.

        Returns
        -------
        np.ndarray[float]
            Scores, array of shape (len(X), ).

        """
        scores = self.calculate_scores(X_transformed)
        pred = scores.mean(axis=1).detach().cpu().numpy()

        return pred

    def get_top_n_sites_by_roc_auc(
        self,
        data: Dict,
        experiment: Experiment = None,
        step: Optional[int] = None
    ):
        """Sites selection algorithm."""

        scores_train = data["scores_train"]
        scores_val = data["scores_val"]
        y_train = data["y_train"]
        y_val = data["y_val"]

        scores_train_detached = scores_train.detach().cpu().numpy()
        scores_val_detached = scores_val.detach().cpu().numpy()
        
        roc_auc_scores_grid = []
        for i in range(len(self.analysis_sites)):
            roc_auc_scores_grid.append(roc_auc_score(y_train, scores_train_detached[:, i]))
        roc_auc_scores_grid = np.array(roc_auc_scores_grid)
        
        H = roc_auc_scores_grid.argsort()[::-1].copy()
        n_opt = 1
        roc_auc_max = 0
        for n in range(1, self.max_num_sites + 1):
            X_val_ = scores_val_detached[:, H[:n]].mean(axis=1)
            roc_auc_ = roc_auc_score(y_val, X_val_)

            logger.info(f"Sites: {[self.analysis_sites[idx] for idx in H[:n]]}")
            logger.info(f"ROC-AUC: {roc_auc_: .3f}")
            if experiment is not None:
                experiment.log_metric(f"Sites selection roc-auc idx_{step}", roc_auc_, step=n)
            if roc_auc_ > roc_auc_max:
                roc_auc_max = roc_auc_
                n_opt = n

        top_sites = [self.analysis_sites[idx] for idx in H[:n_opt]]
        top_site_idxs =  H[:n_opt]
        return top_sites, top_site_idxs
        
    def fit_sites_selection(
        self,
        scores: torch.Tensor,
        y: List[int]
    ) -> torch.Tensor:
        """Sites selection. The method selects no greater than self.max_num_sites best sites from self.analysis_sites
        and returns scores for the selected sites, the best sites, and their indices in the original self.analysis_sites.

        Parameters
        ----------
        scores: torch.Tensor
            Calculated scores for all analysis sites. Tensor of shape (N, len(self.analysis_sites)).
            Result of the calculate_scores method.
        y: List[int]
            Labels.
        
        Returns
        -------
        tuple
            Scores for the selected sites, the best sites, and their indices in the original self.analysis_sites.
        """

        data = self.sites_selection_split_data(scores=scores, y=y)
        top_sites, top_site_idxs = self.get_top_n_sites_by_roc_auc(data)
        top_sites_scores = scores[:, top_site_idxs]
        return top_sites_scores, top_sites, top_site_idxs

    def fit_hyperparameters(
        self,
        X_val: pd.DataFrame,
        y_val: pd.DataFrame,
        experiment: Experiment = None,
        step: Optional[int] = None
    ):
        """Select optimal sites subset given the probe dataset."""
        if not self.sites_selection:
            return self
        if self.sites_selection_mode == "train-val":
            return self
        if self.sites_selection_is_fitted:
            return self
        self.fit_hyperparams_call_count += 1
        logger.info("Sites selection val mode.")

        X_transformed = self.transform(X_val)
        with torch.no_grad():
            scores = self.calculate_scores(X_transformed)
        top_sites, top_site_idxs = self.get_top_n_sites_probe_data(
            scores, y_val, experiment=experiment, step=step
        )
        self.analysis_sites = top_sites
        self.idxs_selected_sites = top_site_idxs
        self.sites_selection_is_fitted = True

        logger.info(f"Final selected sites: {top_sites}. Putted into the self.analysis_sites atttribute.")
        if experiment is not None:
            experiment.log_parameter(f"selected sites ({step})", top_sites)

        logger.info("Sites selection success.")
    def reset(self):
        if self.sites_selection_mode == "train-val":
            if self.sites_selection and self.sites_selection_is_fitted:
                self.analysis_sites = self._passed_analysis_sites
                self.sites_selection_is_fitted = False

    def reset_hyperparams(self):
        if self.sites_selection_mode == "val":
            if self.sites_selection and self.sites_selection_is_fitted:
                self.analysis_sites = self._passed_analysis_sites
                self.sites_selection_is_fitted = False

    def get_top_n_sites_probe_data(
        self,
        scores,
        y,
        experiment: Experiment = None,
        step: Optional[int] = None
    ):
        """Sites selection algorithm."""
        scores = scores.detach().cpu().numpy()
        y = np.array(y)
        
        delta_score_grid = []
        for i in range(len(self.analysis_sites)):
            delta_score_grid.append(scores[y == 1, i].mean() - scores[y == 0, i].mean())
        delta_score_grid = np.array(delta_score_grid)
        
        H = delta_score_grid.argsort()[::-1].copy()
        if self.fixed_sites_size:
            n_opt = self.max_num_sites
            top_sites = [self.analysis_sites[idx] for idx in H[:n_opt]]
            top_site_idxs =  H[:n_opt]

            s = scores[:, H[:n_opt]].mean(axis=1)
            roc_auc_ = roc_auc_score(y, s)
            logger.info(f"self.fixed_sites_size {self.fixed_sites_size} mode.")
            logger.info(f"Sites: {[self.analysis_sites[idx] for idx in top_site_idxs]}")
            logger.info(f"ROC-AUC: {roc_auc_: .3f}")
            return top_sites, top_site_idxs
        
        n_opt = 1
        roc_auc_max = 0
        for n in range(1, self.max_num_sites + 1):
            s = scores[:, H[:n]].mean(axis=1)
            roc_auc_ = roc_auc_score(y, s)

            logger.info(f"Sites: {[self.analysis_sites[idx] for idx in H[:n]]}")
            logger.info(f"ROC-AUC: {roc_auc_: .3f}")
            if experiment is not None:
                experiment.log_metric(f"Sites selection roc-auc idx_{step}", roc_auc_, step=n)
            if roc_auc_ > roc_auc_max:
                roc_auc_max = roc_auc_
                n_opt = n

        top_sites = [self.analysis_sites[idx] for idx in H[:n_opt]]
        top_site_idxs =  H[:n_opt]
        return top_sites, top_site_idxs