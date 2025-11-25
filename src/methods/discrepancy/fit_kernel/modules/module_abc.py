import torch
import torch.nn as nn
from typing import TypedDict, Dict, Any
from abc import ABC, abstractmethod
import warnings
from ...common.utils import TransformedSample

class ModuleInput(TypedDict):
    """Module input instance.

    Parameters
    ----------
    padded_hidden_states_prompts: torch.Tensor
        Padded tensor of prompts from batch in the data space.
        Shape = (N_samples, P_max, n_sites, E), dtype is torch.float.
    padded_hidden_states_responses: torch.Tensor
        Padded tensor of responses from batch in the data space.
        Shape = (N_samples, R_max, n_sites, E), dtype is torch.float.
    prompt_lengths: torch.Tensor
        Tensor of prompt lengths. Shape = (N_samples, n_sites), dtype is torch.long.
    response_lengths: torch.Tensor
        Tensor of response lengths. Shape = (N_samples, n_sites), dtype is torch.long.
    prompt_mask: torch.Tensor
        Mask of padded prompts, dtype is torch.bool.
    response_mask: torch.Tensor
        Mask of padded responses, dtype is torch.bool
    """
    padded_hidden_states_prompts: torch.Tensor
    padded_hidden_states_responses: torch.Tensor
    prompt_lengths: torch.Tensor
    response_lengths: torch.Tensor
    prompt_mask: torch.Tensor
    response_mask: torch.Tensor

class EncoderOutput(TypedDict):
    """Encoder output instance.

    Parameters
    ----------
    padded_prompts_latent: torch.Tensor
        Padded tensor of prompts from batch in the latent space.
        Shape = (N_samples, P_max, n_sites, latent_space_dim), dtype is torch.float.
    padded_responses_latent: torch.Tensor
        Padded tensor of responses from batch in the latent space.
        Shape = (N_samples, R_max, n_sites, latent_space_dim), dtype is torch.float.
    prompt_lengths: torch.Tensor
        Tensor of prompt lengths. Shape = (N_samples, n_sites), dtype is torch.long.
    response_lengths: torch.Tensor
        Tensor of response lengths. Shape = (N_samples, n_sites), dtype is torch.long.
    prompt_mask: torch.Tensor
        Mask of padded prompts, dtype is torch.bool. Shape (N_samples, P_max, n_sites, 1).
    response_mask: torch.Tensor
        Mask of padded responses, dtype is torch.bool Shape (N_samples, R_max, n_sites, 1).
    """
    padded_prompts_latent: torch.Tensor
    padded_responses_latent: torch.Tensor
    prompt_lengths: torch.Tensor
    response_lengths: torch.Tensor
    prompt_mask: torch.Tensor
    response_mask: torch.Tensor

class ModuleOutput(TypedDict):
    """Module output instance.
    """
    encoded_batch: EncoderOutput
    decoded_batch: ModuleInput

class ConfigurableModule(ABC, nn.Module):

    def __init__(self):
        super().__init__()
    
    @property
    def config(self) -> Dict[str, Any]:
        """Model config."""
        if not hasattr(self, "_config"):
            warnings.warn(
                f"""Attribute "_config" not found in {self.__class__.__name__}. """
                f"""Add: self._config = {{"param": value}} to __init__."""
                "The default value will be used: {}",
                UserWarning,
                stacklevel=2
            )
            return {}
        return self._config.copy()
        
    def save(self, path: str, **metadata):
        """Save model checkpoint."""
        checkpoint = {
            "state_dict": self.state_dict(),
            "config": self.config,
            "class_name": self.__class__.__name__,
            "pytorch_version": torch.__version__,
            "metadata": metadata
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str, device: str = 'cpu'):
        """Load model."""
        data = torch.load(path, map_location=device)
        model = cls(**data["config"])
        model.load_state_dict(data["state_dict"])
        model.to(device)
        model.eval()
        return model

    @classmethod
    def load_from_checkpoint(cls, checkpoint: Dict[str, Any], device: str = 'cpu'):
        """Load model."""
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        return model
    

class BaseEncoder(ConfigurableModule, ABC):
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def get_latent_space_tensor(
        self, 
        t: torch.Tensor, 
        lengths: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """Gets a padded tensor t of shape (N_samples, T_max, n_sites, data_space_dim) in data space 
        and a tensor lengths of shape (N_samples, n_sites) of true sequence lengths from t. 
        Returns a tensor t, transformed into latent space, of shape (N_samples, T_max, n_sites, latent_space_dim).

        Parameters
        ----------
        t: torch.Tensor
            Shape is (N_samples, T_max, n_sites, data_space_dim), dtype is torch.float.
        lengths: torch.Tensor
            Shape is (N_samples, n_sites), dtype is torch.long.
        mask: torch.Tensor
            Mask of tensor t. Shape is (N_samples, T_max, n_sites, 1), dtype is torch.float.
        Returns
        -------
        torch.Tensor
            Shape is (N_samples, T_max, n_sites, latent_space_dim), dtype is torch.float
        """
        pass

    def forward(
        self, 
        x: ModuleInput,
    ) -> EncoderOutput:

        prompts = x["padded_hidden_states_prompts"].float()
        responses = x["padded_hidden_states_responses"].float()
        prompt_lengths = x["prompt_lengths"]
        response_lengths = x["response_lengths"]
        prompt_mask = x["prompt_mask"].float()
        response_mask = x["response_mask"].float()

        padded_prompts_latent = self.get_latent_space_tensor(
            prompts,
            prompt_lengths,
            prompt_mask
        ) # shape = (N_samples, P_max, n_sites, latent_space_dim)
        padded_responses_latent = self.get_latent_space_tensor(
            responses,
            response_lengths,
            response_mask
        ) # shape = (N_samples, R_max, n_sites, latent_space_dim)

        res = {}
        res["padded_prompts_latent"] = padded_prompts_latent
        res["padded_responses_latent"] = padded_responses_latent
        res["prompt_lengths"] = prompt_lengths
        res["response_lengths"] = response_lengths
        res["prompt_mask"] = prompt_mask
        res["response_mask"] = response_mask

        return res
    
    @torch.no_grad()
    def per_sample_inference(self, sample: TransformedSample) -> TransformedSample:
        prompt_hidden_states = sample["prompt_hidden_states"] #(n_sites, prompt_len, data_space_dim)
        padded_hidden_states_prompts = prompt_hidden_states.transpose(0, 1).unsqueeze(0)
        prompt_lengths, prompt_mask = self._create_additional_tensors(padded_hidden_states_prompts)

        response_hidden_states = sample["response_hidden_states"] #(n_sites, response_len, data_space_dim)
        padded_hidden_states_responses = response_hidden_states.transpose(0, 1).unsqueeze(0)
        response_lengths, response_mask = self._create_additional_tensors(padded_hidden_states_responses)

        input = {
            "padded_hidden_states_prompts": padded_hidden_states_prompts,
            "padded_hidden_states_responses": padded_hidden_states_responses,
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "prompt_mask": prompt_mask,
            "response_mask": response_mask
        }

        output = self.forward(input)
        result = {
            "prompt": sample["prompt"],
            "response": sample["response"],
            "prompt_hidden_states": output["padded_prompts_latent"].squeeze(0).transpose(0, 1),
            "response_hidden_states": output["padded_responses_latent"].squeeze(0).transpose(0, 1)
        }
        return result

    def _create_additional_tensors(self, t: torch.Tensor):
        _, T, n_sites, _ = t.shape[1]
        lengths = torch.tensor([[T] * n_sites], dtype=torch.long, device=t.device)
        mask = torch.ones(1,  T, n_sites, 1, dtype=t.dtype, device=t.device)
        return lengths, mask

class BaseDecoder(ConfigurableModule, ABC):
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def get_data_space_tensor(
        self, 
        t: torch.Tensor, 
        lengths: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """Gets a padded tensor t of shape (N_samples, T_max, n_sites, data_space_dim) in latent space 
        and a tensor lengths of shape (N_samples, n_sites) of true sequence lengths from t. 
        Returns a tensor t, transformed into data space, of shape (N_samples, T_max, n_sites, latent_space_dim).

        Parameters
        ----------
        t: torch.Tensor
            Shape is (N_samples, T_max, n_sites, latent_space_dim), dtype is torch.float.
        lengths: torch.Tensor
            Shape is (N_samples, n_sites), dtype is torch.long.
        mask: torch.Tensor
            Mask of tensor t. Shape is (N_samples, T_max, n_sites, 1), dtype is torch.float.
        Returns
        -------
        torch.Tensor
            Shape is (N_samples, T_max, n_sites, data_space_dim), dtype is torch.float
        """
        pass    

    def forward(
        self, 
        x: EncoderOutput,
    ) -> ModuleOutput:
        prompts_latent = x["padded_prompts_latent"].float()
        responses_latent = x["padded_responses_latent"].float()
        prompt_lengths = x["prompt_lengths"]
        response_lengths = x["response_lengths"]
        prompt_mask = x["prompt_mask"].float()
        response_mask = x["response_mask"].float()

        padded_prompts_data_space = self.get_data_space_tensor(
            prompts_latent,
            prompt_lengths,
            prompt_mask
        )# shape = (N_samples, P_max, n_sites, output_dim)
        padded_responses_data_space = self.get_data_space_tensor(
            responses_latent,
            response_lengths,
            response_mask
        )# shape = (N_samples, R_max, n_sites, output_dim)

        res = {}
        res["padded_hidden_states_prompts"] = padded_prompts_data_space
        res["padded_hidden_states_responses"] = padded_responses_data_space
        res["prompt_lengths"] = prompt_lengths
        res["response_lengths"] = response_lengths
        res["prompt_mask"] = prompt_mask
        res["response_mask"] = response_mask
        return res

class EncoderDecoderModule(nn.Module):

    def __init__(
        self, 
        encoder: BaseEncoder, 
        decoder: BaseDecoder
    ):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def encode(self, sample: ModuleInput) -> EncoderOutput:
        return self.encoder(sample)

    def decode(self, encoded_sample: EncoderOutput) -> ModuleInput:
        return self.decoder(encoded_sample)
    
    def forward(self, batch: ModuleInput) -> ModuleOutput:
        encoded_batch = self.encode(batch)
        decoded_batch = self.decode(encoded_batch)
        return {"encoded_batch": encoded_batch, "decoded_batch": decoded_batch}
