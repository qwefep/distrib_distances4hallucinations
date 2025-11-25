from turtle import forward
from typing import Literal, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from .base_detector import TransformedSample, DiscrepancyBasedDetector
from dataclasses import dataclass
from ..fit_kernel import EncoderDecoderKernelTrainer
from ..fit_kernel.modules.module_abc import ModuleInput, EncoderOutput
from ..fit_kernel.data_utils import DiscrepancyDataset, DataloaderOutput

from loguru import logger


class IdentityEncoder(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, batch: ModuleInput) -> EncoderOutput:
        return {
            "padded_prompts_latent": batch["padded_hidden_states_prompts"],
            "padded_responses_latent": batch["padded_hidden_states_responses"],
            "prompt_lengths": batch["prompt_lengths"],
            "response_lengths": batch["response_lengths"]
        }


@dataclass
class DetectorWithTrainableKernel(DiscrepancyBasedDetector):
    """Inheritor of the DiscrenacyBasedDetector class. Adds the ability to train the kernel.

    Parameters
    -----------
    kernel_trainer: KernelTrainer, Optional
        An instance of KernelTrainer class or None. Default if None.
    path_to_encoder: str, Optional
        Path to pretrained encoder if available. Default is None.
    kernel_training: bool, Optional
        Flag indicating whether to train the kernel. If True, kernel_trainer must be specified. Default is False.
    kernel_training_device: str, Optional
        Kernel training device. Default is "cpu".




    """
    best_encoder_file_name: str = "best_encoder"
    best_enc_dec_file_name: str = "best_enc_dec_module"
    kernel_trainer: EncoderDecoderKernelTrainer = None
    inference_device: str = None
    encoder_inference_batch_size: int = 8
    
    def __post_init__(self):
        super().__post_init__()
        self.discrepancy_calculating_device = self.kernel_trainer.device
        if self.kernel_trainer is None:
            raise ValueError("kernel_trainer must be specified. Not None.")

        self.kernel_trainer.set_detector(self)
        if self.inference_device is None:
            self.inference_device = self.kernel_trainer.device
        self.kernel_is_fitted = False
    
    def fit(
        self,
        X_transformed: list[TransformedSample],
        y: list[int]
    ) -> "DetectorWithTrainableKernel":
        """Fit the model with the given training data and labels.

        Parameters
        ----------
        X_transformed : list[TransformedSample]
            Result of the transform method.
        y : list[int]
            Target labels.

        Returns
        -------
        DetectorWithTrainableKernel
            Fitted DetectorWithTrainableKernel.

        """
        scores = self.calculate_scores(X_transformed)
        self.idxs_selected_sites = list(range(len(self.analysis_sites)))

        if self.sites_selection:
            logger.info("Sites selection.")
            top_sites_scores, top_sites, top_site_idxs = self.fit_sites_selection(scores, y)
            self.selected_sites = top_sites
            self.idxs_selected_sites = top_site_idxs
            logger.info(f"Final: selected sites: {top_sites}. Putted into the self.selected_sites atttribute")
            self.sites_selection_is_fitted = True
        # print(f"self.idxs_selected_sites: {self.idxs_selected_sites}")
        X_transformed = self._sites_filter(X_transformed, self.idxs_selected_sites)
        self.encoder = self.kernel_trainer.train_module(
            X_transformed=X_transformed,
            y=y,
            best_encoder_file_name=self.best_encoder_file_name,
            best_enc_dec_file_name=self.best_enc_dec_file_name
        )
        self.encoder.to(self.inference_device)
        self.kernel_is_fitted = True
    
    def predict_score(
        self, 
        X_transformed: list[TransformedSample]
    ) -> torch.Tensor:
        """Predict scores based on the discrepancy estimating strategy.

        Parameters
        ----------
        X_transformed : list[TransformedSample]
            Input data for prediction. Collection of hidden states corresponding to prompts and responses.

        Returns
        -------
        torch.Tensor
            Scores, tensor of shape (len(X), ).

        """
        if self.sites_selection and not self.sites_selection_is_fitted:
            raise Exception("Fit required before prediction.")
        if not self.kernel_is_fitted:
            raise Exception("Fit required before prediction.")

        X_transformed = self._sites_filter(X_transformed, self.idxs_selected_sites)

        ds = DiscrepancyDataset(
            X_tranformed=X_transformed, 
            targets=[0 for _ in range(len(X_transformed))],
            n_sites=self.kernel_trainer.n_sites
            )
        dataloader = DataLoader(
            ds,
            batch_size=self.encoder_inference_batch_size,
            shuffle=False,
            collate_fn=ds.collate_fn
        )

        self.encoder.eval()
        scores = []
        with torch.no_grad():
            for batch in dataloader:
                batch_scores = self.get_latent_scores(batch).mean(axis=1) # (N_samples, n_sites)
                scores.extend(batch_scores.tolist())
        scores = np.array(scores)

        return scores

    def get_latent_scores(self, batch: DataloaderOutput) -> np.ndarray:
        padded_hidden_states_prompts = batch["padded_hidden_states_prompts"].to(self.inference_device)
        padded_hidden_states_responses = batch["padded_hidden_states_responses"].to(self.inference_device)
        prompt_lengths = batch["prompt_lengths"] # (N_samples, n_sites)
        response_lengths = batch["response_lengths"] # (N_samples, n_sites)
        prompt_mask = batch["prompt_mask"].float().to(self.inference_device)
        response_mask = batch["response_mask"].float().to(self.inference_device)

        encoder_input = {
            "padded_hidden_states_prompts": padded_hidden_states_prompts,
            "padded_hidden_states_responses": padded_hidden_states_responses,
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "prompt_mask": prompt_mask,
            "response_mask": response_mask
        }
        encoder_output = self.encoder(encoder_input)

        padded_prompts_latent = encoder_output["padded_prompts_latent"] # (N_samples, P_max, n_sites, latent_space_dim)
        padded_responses_latent = encoder_output["padded_responses_latent"] # (N_samples, P_max, n_sites, latent_space_dim)


        prompt_lengths = encoder_output["prompt_lengths"] # (N_samples, n_sites)
        response_lengths = encoder_output["response_lengths"] # (N_samples, n_sites)

        prompts_latent = self.padded_tensor_to_list_of_tensors(padded_prompts_latent, prompt_lengths)
        responses_latent = self.padded_tensor_to_list_of_tensors(padded_responses_latent, response_lengths)

        calculate_scores_input = [
            {"prompt_hidden_states": prompts_latent[i], "response_hidden_states": responses_latent[i]}\
            for i in range(len(prompt_lengths))
        ]
        scores = self.calculate_scores(calculate_scores_input).cpu().numpy() # (N_samples, n_sites)
        return scores

    @staticmethod
    def padded_tensor_to_list_of_tensors(
        padded_tensor: torch.Tensor, 
        lengths: torch.Tensor
    ) -> list[torch.Tensor]:
        """
        padded_tensor.shape = (N_samples, T_max, n_sites, E)
        lengths.shape = (N_samples, n_sites)

        """
        res = []
        for i, t in enumerate(padded_tensor):
            effective_length = lengths[i, 0].item()
            t_sliced = t[:effective_length].transpose(0, 1) #shape = (n_sites, T, E)
            res.append(t_sliced)
        return res

    @staticmethod
    def _sites_filter(
        X_transformed: list[TransformedSample], 
        idxs_sites
    ) -> list[TransformedSample]:
        X_transformed_filtered = [
            {
                "prompt": sample["prompt"],
                "response": sample["response"],
                "prompt_hidden_states": sample["prompt_hidden_states"][idxs_sites],
                "response_hidden_states": sample["response_hidden_states"][idxs_sites]
            } for sample in X_transformed
        ]
        return X_transformed_filtered


        



    
        
        


        
