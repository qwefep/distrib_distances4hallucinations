from typing import TypedDict, Any, Iterator, Iterable, Optional, Dict
import torch
from dataclasses import dataclass, field

@dataclass
class DeepKernelParams:
    # Per-site
    sigma_phi: Optional[torch.Tensor] = None   # (n_sites,) or scalar
    sigma_q: Optional[torch.Tensor] = None     # (n_sites,) or scalar
    site_weights: Optional[torch.Tensor] = None  # (n_sites,)

    # Global params
    eps: Optional[torch.Tensor] = None         # (1,)

    # For future ideas
    extras: Dict[str, Any] = field(default_factory=dict)

    def slice_sites(self, idxs: torch.Tensor | slice) -> "DeepKernelParams":
        def maybe_slice(x):
            return x[idxs] if x is not None else None

        return DeepKernelParams(
            sigma_phi=maybe_slice(self.sigma_phi),
            sigma_q=maybe_slice(self.sigma_q),
            site_weights=maybe_slice(self.site_weights),
            eps=self.eps,
            extras=self.extras
        )
    
    def to_device(self, device: str):
        """Moves all tensors to the specified device."""
        def maybe_to(x):
            return x.to(device) if isinstance(x, torch.Tensor) else x
        return DeepKernelParams(
            sigma_phi=maybe_to(self.sigma_phi),
            sigma_q=maybe_to(self.sigma_q),
            site_weights=maybe_to(self.site_weights),
            eps=maybe_to(self.eps),
            extras=self.extras
        )
    
    def slice_sites(self, idxs) -> "DeepKernelParams":
        def maybe_slice(x):
            return x[idxs] if x is not None else None

        return DeepKernelParams(
            sigma_phi=maybe_slice(self.sigma_phi),
            sigma_q=maybe_slice(self.sigma_q),
            site_weights=maybe_slice(self.site_weights),
            eps=self.eps,
            extras=self.extras
        )
    
@dataclass
class TransformedSample:
    """An instance transformed the prompt and response pair. Needed to specify the return types 
    of the discrepancy based class methods.

    Required fields:
        prompt_hidden_states: torch.Tensor
            Hiddens states of prompt tokens. Tensor of shape (N_SITES, PROMPT_LEN, EMBEDDING_DIM).
        response_hidden_states: torch.Tensor
            Hiddens states of response tokens. Tensor of shape (N_SITES, RESPONSE_LEN, EMBEDDING_DIM).

    Optional fields (used by specific processors):
        prompt: Optional[str]
            Prompt. May be useful for future methods. Default is None.
        response: Optional[str]
            Response. May be useful for future methods. Default is None.
        prompt_hidden_states_latent: Optional[torch.Tensor]
            Hiddens states of prompt tokens in the latent space. May be useful for some methods.
            Tensor of shape (N_SITES, PROMPT_LEN, LATENT_DIM).
        response_hidden_states_latent: Optional[torch.Tensor]
            Hiddens states of response tokens in the latent space. May be useful for some methods.
            Tensor of shape (N_SITES, RESPONSE_LEN, LATENT_DIM).
        
    """
    prompt_hidden_states: torch.Tensor
    response_hidden_states: torch.Tensor
    prompt: Optional[str] = None
    response: Optional[str] = None
    prompt_hidden_states_latent: Optional[torch.Tensor] = None
    response_hidden_states_latent: Optional[torch.Tensor] = None
    deep_kernel_params: Optional[DeepKernelParams] = None

    def slice(self, idxs: Iterable[int]) -> 'TransformedSample':
        """Returns a new TransformedSample with tensors sliced along N_SITES dimension.
        
        Parameters
        ----------
            idxs: Iterable[int]
                Indexes for slicing.
            
        Returns
        -------
            New TransformedSample with sliced tensors.
        """
        sliced_prompt_hidden_states = self.prompt_hidden_states[idxs]
        sliced_response_hidden_states = self.response_hidden_states[idxs]
        
        sliced_prompt_hidden_states_latent = None
        sliced_response_hidden_states_latent = None
        
        if self.prompt_hidden_states_latent is not None:
            sliced_prompt_hidden_states_latent = self.prompt_hidden_states_latent[idxs]
            
        if self.response_hidden_states_latent is not None:
            sliced_response_hidden_states_latent = self.response_hidden_states_latent[idxs]
        
        return TransformedSample(
            prompt_hidden_states=sliced_prompt_hidden_states,
            response_hidden_states=sliced_response_hidden_states,
            prompt=self.prompt,
            response=self.response,
            prompt_hidden_states_latent=sliced_prompt_hidden_states_latent,
            response_hidden_states_latent=sliced_response_hidden_states_latent,
            deep_kernel_params=(
                self.deep_kernel_params.slice_sites(idxs)
                if self.deep_kernel_params is not None
                else None
            )
        )

    def range_slice(self, start_idx: int, end_idx: int) -> 'TransformedSample':
        """Returns a new TransformedSample with tensors sliced along N_SITES dimension.
        
        Parameters
        ----------
            start_idx: int
                Start index for slicing.
            end_idx: int
                End index for slicing.
            
        Returns
        -------
            New TransformedSample with sliced tensors.
        """
        sliced_prompt_hidden_states = self.prompt_hidden_states[start_idx: end_idx]
        sliced_response_hidden_states = self.response_hidden_states[start_idx: end_idx]
        
        sliced_prompt_hidden_states_latent = None
        sliced_response_hidden_states_latent = None
        
        if self.prompt_hidden_states_latent is not None:
            sliced_prompt_hidden_states_latent = self.prompt_hidden_states_latent[start_idx: end_idx]
            
        if self.response_hidden_states_latent is not None:
            sliced_response_hidden_states_latent = self.response_hidden_states_latent[start_idx: end_idx]
        
        return TransformedSample(
            prompt_hidden_states=sliced_prompt_hidden_states,
            response_hidden_states=sliced_response_hidden_states,
            prompt=self.prompt,
            response=self.response,
            prompt_hidden_states_latent=sliced_prompt_hidden_states_latent,
            response_hidden_states_latent=sliced_response_hidden_states_latent,
            deep_kernel_params=(
                self.deep_kernel_params.slice_sites(slice(start_idx, end_idx))
                if self.deep_kernel_params is not None
                else None
            )
        )
    
    def get_site_sample(self, site_idx: int) -> 'TransformedSample':
        """Returns a new TransformedSample for a single site."""
        return self.range_slice(site_idx, site_idx + 1)

    def sliced_batches(self, batch_size: Optional[int] = None) -> Iterator['TransformedSample']:
        """Yields TransformedSamples batched by N_SITES.
        
        Parameters
        ----------
            batch_size: int
                Size of each batch.
            
        Yields
        ------
            TransformedSample instances with batch_size sites each.
        """
        n_sites = self.n_sites
        if batch_size is None:
            batch_size = n_sites
        
        for start_idx in range(0, n_sites, batch_size):
            end_idx = min(start_idx + batch_size, n_sites)
            yield self.range_slice(start_idx, end_idx)

    def to_device(self, device: str):
        """Moves all tensors to the specified device."""
        return TransformedSample(
            prompt_hidden_states=self.prompt_hidden_states.to(device),
            response_hidden_states=self.response_hidden_states.to(device),
            prompt=self.prompt,
            response=self.response,
            prompt_hidden_states_latent=(
                self.prompt_hidden_states_latent.to(device) 
                if self.prompt_hidden_states_latent is not None 
                else None
            ),
            response_hidden_states_latent=(
                self.response_hidden_states_latent.to(device) 
                if self.response_hidden_states_latent is not None 
                else None
            ),
            deep_kernel_params=(
                self.deep_kernel_params.to_device(device)
                if self.deep_kernel_params is not None
                else None
            )
        )
    
    def with_prompt_response_latent(
            self,
            prompt_hidden_states_latent: torch.Tensor,
            response_hidden_states_latent: torch.Tensor
        ) -> 'TransformedSample':
        """Returns a new sample with prompt_hidden_states_latent and response_hidden_states_latent
        added or updated.
        
        Parameters
        ----------
            prompt_hidden_states_latent:
                Hiddens states of prompt tokens in the latent space.
                Tensor of shape (N_SITES, PROMPT_LEN, LATENT_DIM)
            response_hidden_states_latent:
                Hiddens states of response tokens in the latent space.
                Tensor of shape (N_SITES, RESPONSE_LEN, LATENT_DIM)
            
        Returns
        -------
            New TransformedSample with prompt_hidden_states_latent set
        """
        return TransformedSample(
            prompt_hidden_states=self.prompt_hidden_states,
            response_hidden_states=self.response_hidden_states,
            prompt=self.prompt,
            response=self.response,
            prompt_hidden_states_latent=prompt_hidden_states_latent,
            response_hidden_states_latent=response_hidden_states_latent,
            deep_kernel_params=self.deep_kernel_params
        )
    
    def with_deep_kernel_params(self, deep_kernel_params: DeepKernelParams) -> 'TransformedSample':
        return TransformedSample(
            prompt_hidden_states=self.prompt_hidden_states,
            response_hidden_states=self.response_hidden_states,
            prompt=self.prompt,
            response=self.response,
            prompt_hidden_states_latent=self.prompt_hidden_states_latent,
            response_hidden_states_latent=self.response_hidden_states_latent,
            deep_kernel_params=deep_kernel_params
        )
    
    def with_prompt_latent(self, prompt_hidden_states_latent: torch.Tensor) -> 'TransformedSample':
        """Returns a new sample with prompt_hidden_states_latent added or updated.
        
        Parameters
        ----------
            prompt_hidden_states_latent:
                Hiddens states of prompt tokens in the latent space.
                Tensor of shape (N_SITES, PROMPT_LEN, LATENT_DIM)
            
        Returns
        -------
            New TransformedSample with prompt_hidden_states_latent set
        """
        return TransformedSample(
            prompt_hidden_states=self.prompt_hidden_states,
            response_hidden_states=self.response_hidden_states,
            prompt=self.prompt,
            response=self.response,
            prompt_hidden_states_latent=prompt_hidden_states_latent,
            response_hidden_states_latent=self.response_hidden_states_latent,
            deep_kernel_params=self.deep_kernel_params
        )
    
    def with_response_latent(self, response_hidden_states_latent: torch.Tensor) -> 'TransformedSample':
        """Returns a new sample with response_hidden_states_latent added or updated.
        
        Parameters
        ----------
            response_hidden_states_latent:
                Hiddens states of response tokens in the latent space.
                Tensor of shape (N_SITES, RESPONSE_LEN, LATENT_DIM)
            
        Returns
        -------
            New TransformedSample with response_hidden_states_latent set
        """
        return TransformedSample(
            prompt_hidden_states=self.prompt_hidden_states,
            response_hidden_states=self.response_hidden_states,
            prompt=self.prompt,
            response=self.response,
            prompt_hidden_states_latent=self.prompt_hidden_states_latent,
            response_hidden_states_latent=response_hidden_states_latent,
            deep_kernel_params=self.deep_kernel_params
        )
        
    @property
    def device(self):
        return self.prompt_hidden_states.device

    @property
    def n_sites(self):
        return self.prompt_hidden_states.shape[0]

    @property
    def prompt_len(self):
        return self.prompt_hidden_states.shape[1]

    @property
    def response_len(self):
        return self.response_hidden_states.shape[1]
        
    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)
    
    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)
    
    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)
    
    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)
    
    def items(self):
        return [(k, getattr(self, k)) for k in self.keys()]