import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
import numpy as np
from tqdm import tqdm
from dataclasses import dataclass
from .loss import DiscrepancyLoss
from .modules.module_abc import EncoderDecoderModule, ModuleInput, EncoderOutput, ModuleOutput
from typing import TypedDict, Optional, Dict, Any
from torch.utils.data import DataLoader
from tqdm import tqdm
from .data_utils import DataloaderOutput, DiscrepancyDataset
from sklearn.metrics import roc_auc_score
from pathlib import Path
from loguru import logger
from ..common.utils import TransformedSample
from sklearn.model_selection import train_test_split
from collections import defaultdict
from comet_ml import Experiment

class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.max_validation_roc_auc = float("-inf")

    def early_stop(self, validation_roc_auc):
        if validation_roc_auc > self.max_validation_roc_auc:
            self.max_validation_roc_auc = validation_roc_auc
            self.counter = 0
        elif validation_roc_auc < (self.max_validation_roc_auc - self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

@dataclass
class BaseKernelTrainer:
    module: EncoderDecoderModule
    loss_calculator: DiscrepancyLoss
    n_epochs: int
    batch_size: int
    learning_rate: float
    device: str
    enc_dec_module_dir: str
    encoder_dir: str = None
    weight_decay: float = 0
    train_val_split_seed: int = 42
    val_size: float = 0.25
    n_sites: int = -1
    clip_grad: bool = False
    clip_grad_max_norm: float = None
    early_stopping_patience: int = 10
    min_roc_auc_uplift: float = 0.001
    scheduler_patience: int = None
    scheduler_factor: float = 0.5
    log_progress: bool = True
    detector = None

    def __post_init__(self):
        
        self.trainer_config = {
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "train_val_split_seed": self.train_val_split_seed,
            "val_size": self.val_size,
            "n_sites": self.n_sites,
            "clip_grad": self.clip_grad,
            "clip_grad_max_norm": self.clip_grad_max_norm,
            "early_stopping_patience": self.early_stopping_patience,
            "scheduler_patience": self.scheduler_patience,
            "scheduler_factor": self.scheduler_factor
        }

        self.optimizer = torch.optim.AdamW(
            self.module.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        if self.scheduler_patience is None:
            self.scheduler_patience = self.n_epochs

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=self.scheduler_factor,
            patience=self.scheduler_patience,         
            min_lr=1e-6,
            verbose=True
        )

        if self.encoder_dir is not None:
            self.encoder_dir = Path(self.encoder_dir)
            self.encoder_dir.mkdir(parents=True, exist_ok=True)

        self.enc_dec_module_dir = Path(self.enc_dec_module_dir)
        self.enc_dec_module_dir.mkdir(parents=True, exist_ok=True)

        if self.clip_grad and (self.clip_grad_max_norm is None):
            raise ValueError("When clip_grad is True, clip_grad_max_norm should be specified, not None.")

    def set_detector(self, detector):
        self.detector = detector

    def create_dataloaders(
        self, 
        X_transformed: list[TransformedSample],
        y: list[int]
    ):
        X_train, X_val, y_train, y_val = train_test_split(
            X_transformed,
            y,
            test_size=self.val_size,
            random_state=self.train_val_split_seed,
            stratify=y
        )

        train_dataset = DiscrepancyDataset(X_train, y_train, n_sites=self.n_sites)
        val_dataset = DiscrepancyDataset(X_val, y_val, n_sites=self.n_sites)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=train_dataset.collate_fn
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=val_dataset.collate_fn
        )

        return {"Train": train_loader, "Val": val_loader}


    def train_module(
        self, 
        X_transformed: list[TransformedSample],
        y: list[int],
        best_encoder_file_name: str,
        best_enc_dec_file_name: str,
        experiment: Experiment = None
    ):

        self.encoder_file_path = self.encoder_dir / f"{best_encoder_file_name}.pt"
        self.enc_dec_file_path = self.enc_dec_module_dir / f"{best_enc_dec_file_name}.pt"
        
        data_loaders = self.create_dataloaders(X_transformed, y)

        self.reset_history()
        self.module.to(self.device)
        max_val_roc_auc = float("-inf")
        best_epoch = 0

        early_stopper = EarlyStopper(
            patience=self.early_stopping_patience, 
            min_delta=self.min_roc_auc_uplift
        )
        
        self.log_config("Trainer config:", self.trainer_config)
        self.log_config("Encoder config:", self.module.encoder.config)
        self.log_config("Decoder config:", self.module.decoder.config)

        self.log_info(f"Number of trainable parameters:")
        self.log_info(f"\tEncoder: {sum(p.numel() for p in self.module.encoder.parameters())}")
        self.log_info(f"\tDecoder: {sum(p.numel() for p in self.module.decoder.parameters())}")
        self.log_info(f"\tTotal: {sum(p.numel() for p in self.module.parameters())}")

        if experiment is not None:
            experiment.log_parameters(
                {
                    "Trainer config": self.trainer_config,
                    "Encoder config": {
                        "class_name": self.module.encoder.__class__.__name__,
                        "Number of trainable parameters": {
                            sum(p.numel() for p in self.module.encoder.parameters())
                        }, 
                        **self.module.encoder.config
                    },
                    "Decoder config": {
                        "class_name": self.module.decoder.__class__.__name__,
                        "Number of trainable parameters": {
                            sum(p.numel() for p in self.module.decoder.parameters())
                        }, 
                        **self.module.decoder.config
                    }
            })
            experiment.log_parameter("analysis_sites", self.detector.analysis_sites)

        for epoch in range(self.n_epochs):
            train_epoch_results = self.train_epoch(
                data_loaders["Train"]
            )
            train_roc_auc = roc_auc_score(
                train_epoch_results["targets"], train_epoch_results["scores"]
            )
            train_epoch_results["roc_auc"] = train_roc_auc

            self.history["Train"].append(train_epoch_results)

            evaluate_results = self.evaluate(
                data_loaders["Val"]
            )
            val_roc_auc = roc_auc_score(evaluate_results["targets"], evaluate_results["scores"])
            evaluate_results["roc_auc"] = val_roc_auc
            self.history["Val"].append(evaluate_results)
            
            self.scheduler.step(evaluate_results["loss"]["total_loss"])
            self.learning_rates.append(self.scheduler.get_last_lr()[0])

            if val_roc_auc > max_val_roc_auc:
                max_val_roc_auc = val_roc_auc
                best_epoch = epoch
                self.checkpoint()
                if experiment is not None:
                    experiment.log_metric("Best Val ROC-AUC", max_val_roc_auc, step=epoch)

            self.log_info(f"Epoch {epoch + 1}/{self.n_epochs}")
            self.log_info(
                (f"""Train Loss: {train_epoch_results["loss"]["total_loss"]:.4f}, """
                f"""Train ROC-AUC: {train_roc_auc:.4f}"""
            ))
            self.log_info(
                (f"""Valid Loss: {evaluate_results["loss"]["total_loss"]:.4f}, """
                f"""Valid ROC-AUC: {val_roc_auc:.4f}"""
            ))
            self.log_info((f"""Train neg component: {train_epoch_results["loss"]["neg_component"]:.4f}, """
                f"""Val neg component: {evaluate_results["loss"]["neg_component"]:.4f}"""
            ))
            self.log_info((f"""Train pos component: {train_epoch_results["loss"]["pos_component"]:.4f}, """
                f"""Val pos component: {evaluate_results["loss"]["pos_component"]:.4f}"""
            ))
            self.log_info((f"""Train hallu sep term: {train_epoch_results["loss"]["hallu_sep_term"]:.4f}, """
                f"""Val hallu sep term: {evaluate_results["loss"]["hallu_sep_term"]:.4f}"""
            ))
            self.log_info((f"""Train rec component: {train_epoch_results["loss"]["rec_loss"]:.4f}, """
                f"""Val rec component: {evaluate_results["loss"]["rec_loss"]:.4f}"""
            ))

            self.log_info(f"""max_grad_norm: {train_epoch_results["max_grad_norm"]:.5f}""")
            self.log_info(f"""max_grad_norm_clipped: {train_epoch_results["max_grad_norm_clipped"]:.5f}""")
            self.log_info(f"""Best valid roc-auc: {max_val_roc_auc: .4f} on {best_epoch + 1} epoch.""")
            self.log_info(f"""Learning rate after epoch: {self.learning_rates[-1]}""")
            
            if experiment is not None:
                experiment.log_metrics(
                    {
                        **{f"Train loss ({name})": value for name, value in train_epoch_results["loss"].items()},
                        "Train ROC-AUC": train_epoch_results["roc_auc"],
                        "Maximum gradient norm over batches": train_epoch_results["max_grad_norm"],
                        "Maximum clipped gradient norm over batches": train_epoch_results["max_grad_norm_clipped"]
                }, step=epoch)
                experiment.log_metrics(
                    {
                        **{f"Val loss ({name})": value for name, value in evaluate_results["loss"].items()},
                        "Val ROC-AUC": evaluate_results["roc_auc"]
                }, step=epoch)
                experiment.log_metric("Learning rate", self.learning_rates[-1], step=epoch)

            if early_stopper.early_stop(val_roc_auc):
                self.log_info(f"Early stopping on {epoch + 1} epoch.")
                break
        
        self.log_info("The training is finished.")
        self.log_info(f"The encoder is saved in the path: {self.encoder_file_path}")
        self.log_info(f"Best valid roc-auc: {max_val_roc_auc: .4f} on {best_epoch + 1} epoch.")
        self.log_info(f"The encoder-decoder module is saved in the path: {self.enc_dec_file_path}")

        if experiment is not None:
            experiment.log_metric("Final best Val ROC-AUC", max_val_roc_auc)
            experiment.log_model("Best Encoder", str(self.encoder_file_path))

        data_ = torch.load(self.enc_dec_file_path, map_location=self.device)
        self.module.load_state_dict(data_["state_dict"])
        return self.module.encoder

    def train_epoch(self, train_data_loader):
        self.module.train()

        batch_losses = defaultdict(list)

        epoch_results = {
            "loss": {}
        }

        total_scores = []
        total_targets = []
        grad_norms = []
        grad_norms_clipped = []

        for batch in train_data_loader:
            step_results = self.train_step(batch)
            for name, value in step_results["loss"].items():
                batch_losses[name].append(value)

            total_scores.append(step_results["scores"])
            total_targets.append(step_results["targets"])
            grad_norms.append(step_results["grad_norm"])
            grad_norms_clipped.append(step_results["grad_norm_clipped"])

        for name, values in batch_losses.items():
            epoch_results["loss"][name] = np.mean(values)

        epoch_results["scores"] = np.concatenate(total_scores)
        epoch_results["targets"] = np.concatenate(total_targets)
        epoch_results["max_grad_norm"] = np.max(grad_norms)
        epoch_results["max_grad_norm_clipped"] = np.max(grad_norms_clipped)
        return epoch_results
        
    def train_step(self, batch: DataloaderOutput):
        self.optimizer.zero_grad()

        loss_components, scores, targets, _ = self.pipeline_step(batch)
        loss = loss_components["total_loss"]

        ###train step
        loss.backward()
        
        grad_norm = self.compute_gradient_norm_squared()
        if self.clip_grad:
            clip_grad_norm_(self.module.parameters(), max_norm=self.clip_grad_max_norm)

        grad_norm_clipped = self.compute_gradient_norm_squared()

        self.optimizer.step()

        ###output
        loss_components_items = {name: value.item() for name, value in loss_components.items()}
        scores_ = scores.detach().cpu().numpy()
        targets_ = targets.detach().cpu().numpy()

        step_results = {
            "loss": loss_components_items,
            "scores": scores_,
            "targets": targets_,
            "grad_norm": grad_norm,
            "grad_norm_clipped": grad_norm_clipped
        }
        
        return step_results

    def calc_scores(self, encoded_batch: EncoderOutput):
        ###unpacking encoded_batch
        padded_prompts_latent = encoded_batch["padded_prompts_latent"] # (N_samples, P_max, n_sites, latent_space_dim)
        padded_responses_latent = encoded_batch["padded_responses_latent"] # (N_samples, R_max, n_sites, latent_space_dim)


        prompt_lengths = encoded_batch["prompt_lengths"] # (N_samples, n_sites)
        response_lengths = encoded_batch["response_lengths"] # (N_samples, n_sites)

        prompts_latent = self.padded_tensor_to_list_of_tensors(padded_prompts_latent, prompt_lengths)
        responses_latent = self.padded_tensor_to_list_of_tensors(padded_responses_latent, response_lengths)

        ###scores calculating
        calculate_scores_input = [
            {"prompt_hidden_states": prompts_latent[i], "response_hidden_states": responses_latent[i]}\
            for i in range(len(prompt_lengths))
        ]
        scores = self.detector.calculate_scores(calculate_scores_input) # (N_samples, n_sites)
        return scores

    def pipeline_step(self, batch: DataloaderOutput):
        ###unpacking
        padded_hidden_states_prompts = batch["padded_hidden_states_prompts"].to(self.device)
        padded_hidden_states_responses = batch["padded_hidden_states_responses"].to(self.device)
        prompt_lengths = batch["prompt_lengths"] # (N_samples, n_sites)
        response_lengths = batch["response_lengths"] # (N_samples, n_sites)
        prompt_mask = batch["prompt_mask"].float().to(self.device)
        response_mask = batch["response_mask"].float().to(self.device)

        targets = batch["targets"].to(self.device)

        ###module
        module_input = {
            "padded_hidden_states_prompts": padded_hidden_states_prompts,
            "padded_hidden_states_responses": padded_hidden_states_responses,
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "prompt_mask": prompt_mask,
            "response_mask": response_mask
        }
        module_output = self.module(module_input)

        encoded_batch = module_output["encoded_batch"]
        encoded_decoded_batch = module_output["decoded_batch"]

        scores = self.calc_scores(encoded_batch) # (N_samples, n_sites)

        # if torch.isnan(scores).any():
        #     self.nan_scores_log.append(
        #         {"scores": scores, "batch": batch, "module_input": module_input, "module_output": module_output}
        #     )
        scores = scores.mean(axis=1)

        ###loss calculating
        loss_components = self.loss_calculator.final_loss(
            gt_samples=module_input,
            enc_dec_samples=encoded_decoded_batch,
            scores=scores,
            y=targets
        )
        return loss_components, scores, targets, module_output

    @torch.no_grad()
    def evaluate(self, val_loader):
        self.module.eval()

        batch_losses = defaultdict(list)

        evaluate_results = {
            "loss": {}
        }
        total_scores = []
        total_targets = []

        for batch in val_loader:
            evaluate_step_results = self.evaluate_step(batch)
            for name, value in evaluate_step_results["loss"].items():
                batch_losses[name].append(value)

            
            total_scores.append(evaluate_step_results["scores"])
            total_targets.append(evaluate_step_results["targets"])

        for name, values in batch_losses.items():
            evaluate_results["loss"][name] = np.mean(values)
        evaluate_results["scores"] = np.concatenate(total_scores)
        evaluate_results["targets"] = np.concatenate(total_targets)
        return evaluate_results

    @torch.no_grad()
    def evaluate_step(self, batch: DataloaderOutput):
        loss_components, scores, targets, _ = self.pipeline_step(batch)

        ###output
        loss_components_items = {name: value.item() for name, value in loss_components.items()}
        scores_ = scores.detach().cpu().numpy()
        targets_ = targets.detach().cpu().numpy()

        evaluate_step_results = {
            "loss": loss_components_items,
            "scores": scores_,
            "targets": targets_
        }
        return evaluate_step_results  

    def log_info(self, message: str):
        if self.log_progress:
            logger.info(message)

    def log_config(self, title: str, config: Dict[str, Any]):
        self.log_info("=" * 50)
        self.log_info(title)
        self.log_info("\n".join([f"{key}: {value}" for key, value in config.items()]))
        self.log_info("=" * 50)

    def log_info_messages(self, messages: list[str]):
        for message in messages:
            self.log_info(message)

    @staticmethod
    def get_checkpoint_meta(model):
        meta = {
            "state_dict": model.state_dict(),
            "model_class_name": model.__class__.__name__,
            "model_architecture": str(model),
            "pytorch_version": torch.__version__
        }
        return meta

    def checkpoint(self):
        self.module.encoder.save(self.encoder_file_path, **self.trainer_config)

        encoder_decoder_checkpoint = self.get_checkpoint_meta(self.module)
        torch.save(encoder_decoder_checkpoint, self.enc_dec_file_path)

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
        
    def reset_history(self):
        self.history = {"Train": [], "Val": []}
        self.learning_rates = []

    def compute_gradient_norm_squared(self):
        total_norm = 0.0
        for param in self.module.parameters():
            if param.grad is not None:
                param_norm = param.grad.norm()
                total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

@dataclass
class EncoderDecoderKernelTrainer:
    module: EncoderDecoderModule
    loss_calculator: DiscrepancyLoss
    n_epochs: int
    batch_size: int
    learning_rate: float
    device: str
    enc_dec_module_dir: str
    encoder_dir: str = None
    weight_decay: float = 0
    train_val_split_seed: int = 42
    val_size: float = 0.25
    n_sites: int = -1
    clip_grad: bool = False
    clip_grad_max_norm: float = None
    early_stopping_patience: int = 10
    min_roc_auc_uplift: float = 0.001
    scheduler_patience: int = None
    scheduler_factor: float = 0.5
    log_progress: bool = True
    detector = None

    def __post_init__(self):
        
        self.trainer_config = {
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "train_val_split_seed": self.train_val_split_seed,
            "val_size": self.val_size,
            "n_sites": self.n_sites,
            "clip_grad": self.clip_grad,
            "clip_grad_max_norm": self.clip_grad_max_norm,
            "early_stopping_patience": self.early_stopping_patience,
            "scheduler_patience": self.scheduler_patience,
            "scheduler_factor": self.scheduler_factor
        }

        self.optimizer = torch.optim.AdamW(
            self.module.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        if self.scheduler_patience is None:
            self.scheduler_patience = self.n_epochs

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=self.scheduler_factor,
            patience=self.scheduler_patience,         
            min_lr=1e-6,
            verbose=True
        )

        if self.encoder_dir is not None:
            self.encoder_dir = Path(self.encoder_dir)
            self.encoder_dir.mkdir(parents=True, exist_ok=True)

        self.enc_dec_module_dir = Path(self.enc_dec_module_dir)
        self.enc_dec_module_dir.mkdir(parents=True, exist_ok=True)

        if self.clip_grad and (self.clip_grad_max_norm is None):
            raise ValueError("When clip_grad is True, clip_grad_max_norm should be specified, not None.")

    def set_detector(self, detector):
        self.detector = detector

    def create_dataloaders(
        self, 
        X_transformed: list[TransformedSample],
        y: list[int]
    ):
        X_train, X_val, y_train, y_val = train_test_split(
            X_transformed,
            y,
            test_size=self.val_size,
            random_state=self.train_val_split_seed,
            stratify=y
        )

        train_dataset = DiscrepancyDataset(X_train, y_train, n_sites=self.n_sites)
        val_dataset = DiscrepancyDataset(X_val, y_val, n_sites=self.n_sites)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=train_dataset.collate_fn
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=val_dataset.collate_fn
        )

        return {"Train": train_loader, "Val": val_loader}


    def train_module(
        self, 
        X_transformed: list[TransformedSample],
        y: list[int],
        best_encoder_file_name: str,
        best_enc_dec_file_name: str,
        experiment: Experiment = None
    ):

        self.encoder_file_path = self.encoder_dir / f"{best_encoder_file_name}.pt"
        self.enc_dec_file_path = self.enc_dec_module_dir / f"{best_enc_dec_file_name}.pt"
        
        data_loaders = self.create_dataloaders(X_transformed, y)

        self.reset_history()
        self.module.to(self.device)
        max_val_roc_auc = float("-inf")
        best_epoch = 0

        early_stopper = EarlyStopper(
            patience=self.early_stopping_patience, 
            min_delta=self.min_roc_auc_uplift
        )
        
        self.log_config("Trainer config:", self.trainer_config)
        self.log_config("Encoder config:", self.module.encoder.config)
        self.log_config("Decoder config:", self.module.decoder.config)

        self.log_info(f"Number of trainable parameters:")
        self.log_info(f"\tEncoder: {sum(p.numel() for p in self.module.encoder.parameters())}")
        self.log_info(f"\tDecoder: {sum(p.numel() for p in self.module.decoder.parameters())}")
        self.log_info(f"\tTotal: {sum(p.numel() for p in self.module.parameters())}")

        if experiment is not None:
            experiment.log_parameters(
                {
                    "Trainer config": self.trainer_config,
                    "Encoder config": {
                        "class_name": self.module.encoder.__class__.__name__,
                        "Number of trainable parameters": {
                            sum(p.numel() for p in self.module.encoder.parameters())
                        }, 
                        **self.module.encoder.config
                    },
                    "Decoder config": {
                        "class_name": self.module.decoder.__class__.__name__,
                        "Number of trainable parameters": {
                            sum(p.numel() for p in self.module.decoder.parameters())
                        }, 
                        **self.module.decoder.config
                    }
            })
            experiment.log_parameter("analysis_sites", self.detector.analysis_sites)

        for epoch in range(self.n_epochs):
            train_epoch_results = self.train_epoch(
                data_loaders["Train"]
            )
            train_roc_auc = roc_auc_score(
                train_epoch_results["targets"], train_epoch_results["scores"]
            )
            train_epoch_results["roc_auc"] = train_roc_auc

            self.history["Train"].append(train_epoch_results)

            evaluate_results = self.evaluate(
                data_loaders["Val"]
            )
            val_roc_auc = roc_auc_score(evaluate_results["targets"], evaluate_results["scores"])
            evaluate_results["roc_auc"] = val_roc_auc
            self.history["Val"].append(evaluate_results)
            
            self.scheduler.step(evaluate_results["loss"]["total_loss"])
            self.learning_rates.append(self.scheduler.get_last_lr()[0])

            if val_roc_auc > max_val_roc_auc:
                max_val_roc_auc = val_roc_auc
                best_epoch = epoch
                self.checkpoint()
                if experiment is not None:
                    experiment.log_metric("Best Val ROC-AUC", max_val_roc_auc, step=epoch)

            self.log_info(f"Epoch {epoch + 1}/{self.n_epochs}")
            self.log_info(
                (f"""Train Loss: {train_epoch_results["loss"]["total_loss"]:.4f}, """
                f"""Train ROC-AUC: {train_roc_auc:.4f}"""
            ))
            self.log_info(
                (f"""Valid Loss: {evaluate_results["loss"]["total_loss"]:.4f}, """
                f"""Valid ROC-AUC: {val_roc_auc:.4f}"""
            ))
            self.log_info((f"""Train neg component: {train_epoch_results["loss"]["neg_component"]:.4f}, """
                f"""Val neg component: {evaluate_results["loss"]["neg_component"]:.4f}"""
            ))
            self.log_info((f"""Train pos component: {train_epoch_results["loss"]["pos_component"]:.4f}, """
                f"""Val pos component: {evaluate_results["loss"]["pos_component"]:.4f}"""
            ))
            self.log_info((f"""Train hallu sep term: {train_epoch_results["loss"]["hallu_sep_term"]:.4f}, """
                f"""Val hallu sep term: {evaluate_results["loss"]["hallu_sep_term"]:.4f}"""
            ))
            self.log_info((f"""Train rec component: {train_epoch_results["loss"]["rec_loss"]:.4f}, """
                f"""Val rec component: {evaluate_results["loss"]["rec_loss"]:.4f}"""
            ))

            self.log_info(f"""max_grad_norm: {train_epoch_results["max_grad_norm"]:.5f}""")
            self.log_info(f"""max_grad_norm_clipped: {train_epoch_results["max_grad_norm_clipped"]:.5f}""")
            self.log_info(f"""Best valid roc-auc: {max_val_roc_auc: .4f} on {best_epoch + 1} epoch.""")
            self.log_info(f"""Learning rate after epoch: {self.learning_rates[-1]}""")
            
            if experiment is not None:
                experiment.log_metrics(
                    {
                        **{f"Train loss ({name})": value for name, value in train_epoch_results["loss"].items()},
                        "Train ROC-AUC": train_epoch_results["roc_auc"],
                        "Maximum gradient norm over batches": train_epoch_results["max_grad_norm"],
                        "Maximum clipped gradient norm over batches": train_epoch_results["max_grad_norm_clipped"]
                }, step=epoch)
                experiment.log_metrics(
                    {
                        **{f"Val loss ({name})": value for name, value in evaluate_results["loss"].items()},
                        "Val ROC-AUC": evaluate_results["roc_auc"]
                }, step=epoch)
                experiment.log_metric("Learning rate", self.learning_rates[-1], step=epoch)

            if early_stopper.early_stop(val_roc_auc):
                self.log_info(f"Early stopping on {epoch + 1} epoch.")
                break
        
        self.log_info("The training is finished.")
        self.log_info(f"The encoder is saved in the path: {self.encoder_file_path}")
        self.log_info(f"Best valid roc-auc: {max_val_roc_auc: .4f} on {best_epoch + 1} epoch.")
        self.log_info(f"The encoder-decoder module is saved in the path: {self.enc_dec_file_path}")

        if experiment is not None:
            experiment.log_metric("Final best Val ROC-AUC", max_val_roc_auc)
            experiment.log_model("Best Encoder", str(self.encoder_file_path))

        data_ = torch.load(self.enc_dec_file_path, map_location=self.device)
        self.module.load_state_dict(data_["state_dict"])
        return self.module.encoder

    def train_epoch(self, train_data_loader):
        self.module.train()

        batch_losses = defaultdict(list)

        epoch_results = {
            "loss": {}
        }

        total_scores = []
        total_targets = []
        grad_norms = []
        grad_norms_clipped = []

        for batch in train_data_loader:
            step_results = self.train_step(batch)
            for name, value in step_results["loss"].items():
                batch_losses[name].append(value)

            total_scores.append(step_results["scores"])
            total_targets.append(step_results["targets"])
            grad_norms.append(step_results["grad_norm"])
            grad_norms_clipped.append(step_results["grad_norm_clipped"])

        for name, values in batch_losses.items():
            epoch_results["loss"][name] = np.mean(values)

        epoch_results["scores"] = np.concatenate(total_scores)
        epoch_results["targets"] = np.concatenate(total_targets)
        epoch_results["max_grad_norm"] = np.max(grad_norms)
        epoch_results["max_grad_norm_clipped"] = np.max(grad_norms_clipped)
        return epoch_results
        
    def train_step(self, batch: DataloaderOutput):
        self.optimizer.zero_grad()

        loss_components, scores, targets, _ = self.pipeline_step(batch)
        loss = loss_components["total_loss"]

        ###train step
        loss.backward()
        
        grad_norm = self.compute_gradient_norm_squared()
        if self.clip_grad:
            clip_grad_norm_(self.module.parameters(), max_norm=self.clip_grad_max_norm)

        grad_norm_clipped = self.compute_gradient_norm_squared()

        self.optimizer.step()

        ###output
        loss_components_items = {name: value.item() for name, value in loss_components.items()}
        scores_ = scores.detach().cpu().numpy()
        targets_ = targets.detach().cpu().numpy()

        step_results = {
            "loss": loss_components_items,
            "scores": scores_,
            "targets": targets_,
            "grad_norm": grad_norm,
            "grad_norm_clipped": grad_norm_clipped

        }
        
        return step_results

    def calc_scores(self, encoded_batch: EncoderOutput):
        ###unpacking encoded_batch
        padded_prompts_latent = encoded_batch["padded_prompts_latent"] # (N_samples, P_max, n_sites, latent_space_dim)
        padded_responses_latent = encoded_batch["padded_responses_latent"] # (N_samples, R_max, n_sites, latent_space_dim)


        prompt_lengths = encoded_batch["prompt_lengths"] # (N_samples, n_sites)
        response_lengths = encoded_batch["response_lengths"] # (N_samples, n_sites)

        prompts_latent = self.padded_tensor_to_list_of_tensors(padded_prompts_latent, prompt_lengths)
        responses_latent = self.padded_tensor_to_list_of_tensors(padded_responses_latent, response_lengths)

        ###scores calculating
        calculate_scores_input = [
            {"prompt_hidden_states": prompts_latent[i], "response_hidden_states": responses_latent[i]}\
            for i in range(len(prompt_lengths))
        ]
        scores = self.detector.calculate_scores(calculate_scores_input) # (N_samples, n_sites)
        return scores

    def pipeline_step(self, batch: DataloaderOutput):
        ###unpacking
        padded_hidden_states_prompts = batch["padded_hidden_states_prompts"].to(self.device)
        padded_hidden_states_responses = batch["padded_hidden_states_responses"].to(self.device)
        prompt_lengths = batch["prompt_lengths"] # (N_samples, n_sites)
        response_lengths = batch["response_lengths"] # (N_samples, n_sites)
        prompt_mask = batch["prompt_mask"].float().to(self.device)
        response_mask = batch["response_mask"].float().to(self.device)

        targets = batch["targets"].to(self.device)

        ###module
        module_input = {
            "padded_hidden_states_prompts": padded_hidden_states_prompts,
            "padded_hidden_states_responses": padded_hidden_states_responses,
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "prompt_mask": prompt_mask,
            "response_mask": response_mask
        }
        module_output = self.module(module_input)

        encoded_batch = module_output["encoded_batch"]
        encoded_decoded_batch = module_output["decoded_batch"]

        scores = self.calc_scores(encoded_batch) # (N_samples, n_sites)

        # if torch.isnan(scores).any():
        #     self.nan_scores_log.append(
        #         {"scores": scores, "batch": batch, "module_input": module_input, "module_output": module_output}
        #     )
        scores = scores.mean(axis=1)

        ###loss calculating
        loss_components = self.loss_calculator.final_loss(
            gt_samples=module_input,
            enc_dec_samples=encoded_decoded_batch,
            scores=scores,
            y=targets
        )
        return loss_components, scores, targets, module_output

    @torch.no_grad()
    def evaluate(self, val_loader):
        self.module.eval()

        batch_losses = defaultdict(list)

        evaluate_results = {
            "loss": {}
        }
        total_scores = []
        total_targets = []

        for batch in val_loader:
            evaluate_step_results = self.evaluate_step(batch)
            for name, value in evaluate_step_results["loss"].items():
                batch_losses[name].append(value)

            
            total_scores.append(evaluate_step_results["scores"])
            total_targets.append(evaluate_step_results["targets"])

        for name, values in batch_losses.items():
            evaluate_results["loss"][name] = np.mean(values)
        evaluate_results["scores"] = np.concatenate(total_scores)
        evaluate_results["targets"] = np.concatenate(total_targets)
        return evaluate_results

    @torch.no_grad()
    def evaluate_step(self, batch: DataloaderOutput):
        loss_components, scores, targets, _ = self.pipeline_step(batch)

        ###output
        loss_components_items = {name: value.item() for name, value in loss_components.items()}
        scores_ = scores.detach().cpu().numpy()
        targets_ = targets.detach().cpu().numpy()

        evaluate_step_results = {
            "loss": loss_components_items,
            "scores": scores_,
            "targets": targets_
        }
        return evaluate_step_results  

    def log_info(self, message: str):
        if self.log_progress:
            logger.info(message)

    def log_config(self, title: str, config: Dict[str, Any]):
        self.log_info("=" * 50)
        self.log_info(title)
        self.log_info("\n".join([f"{key}: {value}" for key, value in config.items()]))
        self.log_info("=" * 50)

    def log_info_messages(self, messages: list[str]):
        for message in messages:
            self.log_info(message)

    @staticmethod
    def get_checkpoint_meta(model):
        meta = {
            "state_dict": model.state_dict(),
            "model_class_name": model.__class__.__name__,
            "model_architecture": str(model),
            "pytorch_version": torch.__version__
        }
        return meta

    def checkpoint(self):
        self.module.encoder.save(self.encoder_file_path, **self.trainer_config)

        encoder_decoder_checkpoint = self.get_checkpoint_meta(self.module)
        torch.save(encoder_decoder_checkpoint, self.enc_dec_file_path)

    @staticmethod
    def padded_tensor_to_list_of_tensors(padded_tensor: torch.Tensor, lengths: torch.Tensor) -> list[torch.Tensor]:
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
        
    def reset_history(self):
        self.history = {"Train": [], "Val": []}
        self.learning_rates = []

    def compute_gradient_norm_squared(self):
        total_norm = 0.0
        for param in self.module.parameters():
            if param.grad is not None:
                param_norm = param.grad.norm()
                total_norm += param_norm.item() ** 2
        return total_norm ** 0.5



    
