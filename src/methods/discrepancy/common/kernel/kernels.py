import torch
import torch.nn as nn
from ..cost_function.module import CostFunction
from typing import Literal, Optional
from ..utils import TransformedSample
from loguru import logger

def _pairwise_triu_values(dist: torch.Tensor) -> torch.Tensor:
    """
    dist: (B, T, T)
    returns: (B, T*(T-1)/2) values from upper triangle (excluding diag)
    """
    B, T, _ = dist.shape
    triu = torch.triu_indices(T, T, offset=1, device=dist.device)
    return dist[:, triu[0], triu[1]]

def _bandwidth_from_dist(
    dist: torch.Tensor,
    heuristic: Literal["mean", "median"] = "median",
) -> torch.Tensor:
    """
    dist: (B, T, T) distances OR already-powered distances (depends on caller)
    returns: (B, 1, 1)
    """
    B, T, _ = dist.shape
    if heuristic == "mean":
        # exclude diagonal
        denom = T * T - T
        bw = dist.detach().sum(dim=(-1, -2)) / denom
        return bw.view(B, 1, 1)
    elif heuristic == "median":
        vals = _pairwise_triu_values(dist)
        bw = torch.median(vals, dim=1).values.detach()
        return bw.view(B, 1, 1)
    else:
        raise ValueError(f"Unsupported heuristic: {heuristic}")

def _kernel_multipliers(n_kernels: int, mul_factor: float, device: torch.device, dtype: torch.dtype):
    # centered powers: mul_factor ** (k - n//2)
    exps = torch.arange(n_kernels, device=device, dtype=dtype) - (n_kernels // 2)
    return mul_factor ** exps  # (n_kernels,)

def _pool_xy(sample: TransformedSample) -> torch.Tensor:
    X = sample.prompt_hidden_states
    Y = sample.response_hidden_states
    return torch.cat([X, Y], dim=1).float()  # (B, T, E)


class CostKernel(nn.Module):
    def __init__(self, cost_function: CostFunction):
        super().__init__()
        self.cost_function = cost_function

    def forward(self, sample: TransformedSample) -> torch.Tensor:
        X = sample.prompt_hidden_states
        Y = sample.response_hidden_states
        X_Y = torch.concatenate([X, Y], dim=1) # X_Y.shape == (B, T, E)
        return -self.cost_function(X_Y, X_Y)

class RBFKernel(nn.Module):
    def __init__(
        self,
        n_kernels: int = 1,
        mul_factor: float = 2.0,
        bandwidth: float | None = None,
        bandwidth_heuristic: Literal["mean", "median"] = "median",
        bandwidth_mode: Literal["classical", "powered"] = "powered",
        p_norm_distance: float = 2
    ):
        """
        RBF kernel with a specified parameters. Default kernel is k(x, y) = exp(-||x - y||_2^2 / (2 * m)),
        where m = median({||z_i - z_j||_2^2; i < j}) with Z = {z_1, ... , z_N}, where Z is all samples pooled
        from both groups.

        Parameters
        ----------
        n_kernels: int
            Number of kernels. Default is 1.
        mul_factor: float
            Multiplication factor for the bandwidth multipliers of the form mul_factor ** k. Default is 2.
        bandwidth: Optional[float]
            Bandwidth value b for RBF kernel k(x, y) = exp(-||x - y||_p^p / m * b). 
            If None, the bandwidth is estimated using the heuristic passed to bandwidth_heuristic.
            Default is None.
        bandwidth_heuristic: Literal["mean", "median"]
            Bandwidth heuristic to use. Default is "median".
        p_norm_distance: float
            p for ||x - y||_p^p to use in exponent of RBF kernel k(x, y) = exp(-||x - y||_p^p / b).
            Default is 2.
        """

        super().__init__()
        self.n_kernels = n_kernels
        self.bandwidth_multipliers = mul_factor ** (torch.arange(n_kernels) - n_kernels // 2).to(float)
        # self.register_buffer(
        #     "bandwidth_multipliers",
        #     (mul_factor ** (torch.arange(n_kernels) - n_kernels // 2)).float()
        # )
        self.bandwidth = bandwidth
        if bandwidth_heuristic not in ["mean", "median"]:
            raise ValueError(
                f"Unsupported bandwidth heuristic: {bandwidth_heuristic}. Must be 'mean' or 'median'."
                )
        self.bandwidth_heuristic = bandwidth_heuristic
        self.bandwidth_mode = bandwidth_mode
        self.p_norm_distance = p_norm_distance

    def get_bandwith(self, distances: torch.Tensor):
        if self.bandwidth is not None:
            return self.bandwidth

        T = distances.shape[1]
        if self.bandwidth_heuristic == "mean":
            if self.bandwidth_mode == "classical":
                sigma = distances.detach().sum(axis=(-1, -2)) / (T**2 - T)
                return (sigma ** self.p_norm_distance).view(-1, 1, 1)
            elif self.bandwidth_mode == "powered":
                bandwith = (distances ** self.p_norm_distance).detach().sum(axis=(-1, -2)) / (T**2 - T)
                return bandwith.view(-1, 1, 1)
            
        elif self.bandwidth_heuristic == "median":
            triu_indices = torch.triu_indices(T, T, offset=1)
            if self.bandwidth_mode == "classical":
                sigma = torch.median(
                    distances[:, triu_indices[0], triu_indices[1]],
                    dim=1
                ).values.detach()
                return (sigma ** self.p_norm_distance).view(-1, 1, 1)
            elif self.bandwidth_mode == "powered":
                bandwith = torch.median(
                    (distances ** self.p_norm_distance)[:, triu_indices[0], triu_indices[1]],
                    dim=1
                ).values.detach()
                return bandwith.view(-1, 1, 1)
            
    def forward(self, sample: TransformedSample):
        X = sample.prompt_hidden_states
        Y = sample.response_hidden_states
        X_Y = torch.concatenate([X, Y], dim=1).float() # X_Y.shape == (B, T, E)
        
        distances = torch.cdist(X_Y, X_Y, p=self.p_norm_distance) # (B, T, T)
        bandwidth = self.get_bandwith(distances)
        kl = 0
        for mp in self.bandwidth_multipliers:
            kl += torch.exp(-(distances ** self.p_norm_distance) / (mp * bandwidth))
        return kl # (B, T, T)


class CosineRBFKernel(nn.Module):
    def __init__(
        self,
        n_kernels: int = 1,
        mul_factor: float = 2.0,
        bandwidth: float | None = None,
        bandwidth_heuristic: Literal["mean", "median"] = "median",
        eps: float = 1e-8,
    ):
        super().__init__()
        self.n_kernels = n_kernels
        self.mul_factor = mul_factor
        self.bandwidth = bandwidth
        self.bandwidth_heuristic = bandwidth_heuristic
        self.eps = eps

    def _get_bandwidth(self, dist: torch.Tensor) -> torch.Tensor:
        if self.bandwidth is not None:
            B = dist.shape[0]
            return torch.full((B, 1, 1), float(self.bandwidth), device=dist.device, dtype=dist.dtype)
        return _bandwidth_from_dist(dist, heuristic=self.bandwidth_heuristic)

    def forward(self, sample: TransformedSample) -> torch.Tensor:
        Z = _pool_xy(sample)  # (B,T,E)

        # normalize to sphere
        Z = Z / (Z.norm(dim=-1, keepdim=True) + self.eps)

        # cosine similarity
        cos = torch.matmul(Z, Z.transpose(1, 2))  # (B,T,T)
        cos = torch.clamp(cos, -1.0, 1.0)

        # cosine distance
        dist = 1.0 - cos

        bw = self._get_bandwidth(dist)
        multipliers = _kernel_multipliers(self.n_kernels, self.mul_factor, dist.device, dist.dtype)

        K = 0.0
        for mp in multipliers:
            K = K + torch.exp(-dist / (mp * bw + 1e-12))
        return K

class ShrunkMahalanobisRBFKernel(nn.Module):
    def __init__(
        self,
        n_kernels: int = 1,
        mul_factor: float = 2.0,
        bandwidth: float | None = None,
        bandwidth_heuristic: Literal["mean", "median"] = "median",
        shrinkage: float = 0.05,  # λ
        target: Literal["identity", "diagonal"] = "identity",
        center: bool = True,
        eps: float = 1e-6,
    ):
        """
        shrinkage: λ in Σ_shr = (1-λ)Σ + λT, where T is identity or diagonal(Σ).
        center: whether to subtract per-sample mean before covariance.
        """
        super().__init__()
        self.n_kernels = n_kernels
        self.mul_factor = mul_factor
        self.bandwidth = bandwidth
        self.bandwidth_heuristic = bandwidth_heuristic
        self.shrinkage = shrinkage
        self.target = target
        self.center = center
        self.eps = eps

    def _get_bandwidth(self, mahal_sq: torch.Tensor) -> torch.Tensor:
        if self.bandwidth is not None:
            B = mahal_sq.shape[0]
            return torch.full((B, 1, 1), float(self.bandwidth), device=mahal_sq.device, dtype=mahal_sq.dtype)
        return _bandwidth_from_dist(mahal_sq, heuristic=self.bandwidth_heuristic)

    @staticmethod
    def _batched_cov(Z: torch.Tensor, center: bool) -> torch.Tensor:
        """
        Z: (B, T, E)
        returns Σ: (B, E, E)
        """
        B, T, E = Z.shape
        if center:
            Zc = Z - Z.mean(dim=1, keepdim=True)
        else:
            Zc = Z
        # (B,E,T) @ (B,T,E) / (T-1)
        cov = (Zc.transpose(1, 2) @ Zc) / max(T - 1, 1)
        return cov

    def _shrunk_precision(self, cov: torch.Tensor) -> torch.Tensor:
        """
        cov: (B,E,E)
        returns precision A = Σ_shr^{-1}: (B,E,E)
        """
        B, E, _ = cov.shape
        lam = float(self.shrinkage)

        if self.target == "identity":
            # scale identity by average variance to keep scale sane
            avg_var = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1)  # (B,)
            Tmat = torch.eye(E, device=cov.device, dtype=cov.dtype).unsqueeze(0) * avg_var.view(B, 1, 1)
        elif self.target == "diagonal":
            diag = cov.diagonal(dim1=-2, dim2=-1)
            Tmat = torch.diag_embed(diag)
        else:
            raise ValueError(f"Unsupported target: {self.target}")

        cov_shr = (1.0 - lam) * cov + lam * Tmat
        # Add eps*I for numerical stability
        cov_shr = cov_shr + self.eps * torch.eye(E, device=cov.device, dtype=cov.dtype).unsqueeze(0)

        # Precision via Cholesky solve (stable)
        L = torch.linalg.cholesky(cov_shr)  # (B,E,E)
        I = torch.eye(E, device=cov.device, dtype=cov.dtype).unsqueeze(0).expand(B, -1, -1)
        precision = torch.cholesky_solve(I, L)  # (B,E,E)
        return precision

    @staticmethod
    def _pairwise_mahalanobis_sq(Z: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        Z: (B,T,E)
        A: (B,E,E) SPD precision
        returns D: (B,T,T) where D_ij = (z_i-z_j)^T A (z_i-z_j)
        Efficient via Gram: xAx + yAy - 2 xAy
        """
        # ZA = Z @ A  -> (B,T,E)
        ZA = torch.matmul(Z, A)  # (B,T,E)
        # xAx = sum_e Z_e * (ZA)_e
        xAx = (ZA * Z).sum(dim=-1)  # (B,T)
        # Gram = Z A Z^T = ZA @ Z^T
        G = torch.matmul(ZA, Z.transpose(1, 2))  # (B,T,T)
        D = xAx.unsqueeze(-1) + xAx.unsqueeze(-2) - 2.0 * G
        return torch.clamp(D, min=0.0)

    def forward(self, sample: TransformedSample) -> torch.Tensor:
        Z = _pool_xy(sample)  # (B,T,E)

        cov = self._batched_cov(Z, center=self.center)  # (B,E,E)
        A = self._shrunk_precision(cov)                 # (B,E,E)

        D = self._pairwise_mahalanobis_sq(Z, A)         # (B,T,T) squared Mahalanobis distance

        bw = self._get_bandwidth(D)  # in same units as D
        multipliers = _kernel_multipliers(self.n_kernels, self.mul_factor, D.device, D.dtype)

        K = 0.0
        for mp in multipliers:
            K = K + torch.exp(-D / (mp * bw + 1e-12))
        return K  # (B,T,T)


class DeepRBFKernel(nn.Module):
    def __init__(
        self,
        mode: Literal["data_space-latent_space", "latent-space", "data-space"] = "data_space-latent_space",
        p_norm_distance: float = 2
    ):
        """
        Parameters
        ----------
        p_norm_distance: float
            p for ||x - y||_p^p to use in exponent of RBF kernel k(x, y) = exp(-||x - y||_p^p / b).
            Default is 2.
        """

        super().__init__()

        self.mode = mode
        self.p_norm_distance = p_norm_distance
            
    def _base_kernel(self, distances, sigma):
        return torch.exp(-distances / (2 * sigma.view(-1, 1, 1) ** self.p_norm_distance))
    
    def _data_space_kernel(self, sample: TransformedSample):
        X = sample.prompt_hidden_states
        Y = sample.response_hidden_states
        X_Y = torch.concatenate([X, Y], dim=1).float() # X_Y.shape == (B, T, data_dim)
        distances = torch.cdist(X_Y, X_Y, p=self.p_norm_distance) ** self.p_norm_distance # (B, T, T)
        sigma = sample.deep_kernel_params.sigma_q #(B,)
        return self._base_kernel(distances, sigma)
    
    def _latent_space_kernel(self, sample: TransformedSample):
        X = sample.prompt_hidden_states_latent
        Y = sample.response_hidden_states_latent
        X_Y = torch.concatenate([X, Y], dim=1).float() # X_Y.shape == (B, T, data_dim)
        distances = torch.cdist(X_Y, X_Y, p=self.p_norm_distance) ** self.p_norm_distance # (B, T, T)
        sigma = sample.deep_kernel_params.sigma_phi #(B,)
        return self._base_kernel(distances, sigma)
    
    def forward(self, sample: TransformedSample):
        assert sample.deep_kernel_params is not None, "Something wrong! DeepKernelParams attribute is None!"

        if self.mode == "data-space":
            return self._data_space_kernel(sample)
        elif self.mode == "latent-space":
            return self._latent_space_kernel(sample)
        elif self.mode == "data_space-latent_space":
            eps = sample.deep_kernel_params.eps #(1,)
            latent_kl = self._latent_space_kernel(sample)
            ds_kl = self._data_space_kernel(sample)
            kl = ((1 - eps) * latent_kl + eps) * ds_kl
            return kl
        else:
            raise ValueError(f"Unknown kernel mode: {self.mode}.")

class DeepMulFactorRBFKernel(RBFKernel):
    def __init__(
        self,
        # deep kernel params
        mode: Literal["data_space-latent_space", "latent-space", "data-space"] = "data-space",
        
        # rbf kernel params
        n_kernels: int = 1,
        mul_factor: float = 2.0,
        bandwidth_heuristic: Literal["mean", "median"] = "median",
        bandwidth_mode: Literal["classical", "powered"] = "powered",
        p_norm_distance: float = 2
    ):
        super().__init__(
            n_kernels=n_kernels,
            mul_factor=mul_factor,
            bandwidth_heuristic=bandwidth_heuristic,
            bandwidth_mode=bandwidth_mode,
            p_norm_distance=p_norm_distance
        )
        self.mode = mode
    
    def _base_kernel(
            self,
            distances: torch.Tensor,
            bandwith: torch.Tensor,
            mp: int = 1
        ):
        return torch.exp(-(distances ** self.p_norm_distance) / (mp * bandwith))
    
    def _data_space_kernel(self, sample: TransformedSample, mp: int = 1):
        X = sample.prompt_hidden_states
        Y = sample.response_hidden_states
        X_Y = torch.concatenate([X, Y], dim=1).float() # X_Y.shape == (B, T, data_dim)
        distances = torch.cdist(X_Y, X_Y, p=self.p_norm_distance) # (B, T, T)
        base_bandwith = self.get_bandwith(distances) # (B, 1, 1)
        mul_factor = sample.deep_kernel_params.sigma_q.view(-1, 1, 1) #(B, 1, 1)
        return self._base_kernel(distances, base_bandwith * mul_factor, mp)
    
    def _latent_space_kernel(self, sample: TransformedSample, mp: int = 1):
        X = sample.prompt_hidden_states_latent
        Y = sample.response_hidden_states_latent
        X_Y = torch.concatenate([X, Y], dim=1).float() # X_Y.shape == (B, T, data_dim)
        distances = torch.cdist(X_Y, X_Y, p=self.p_norm_distance) # (B, T, T)
        base_bandwith = self.get_bandwith(distances)
        mul_factor = sample.deep_kernel_params.sigma_phi.view(-1, 1, 1) #(B, 1, 1)
        return self._base_kernel(distances, base_bandwith * mul_factor, mp)
    
    def _kernel_matrix(self, sample: TransformedSample, mp: int = 1):
        if self.mode == "data-space":
            return self._data_space_kernel(sample, mp)
        elif self.mode == "latent-space":
            return self._latent_space_kernel(sample, mp)
        elif self.mode == "data_space-latent_space":
            eps = sample.deep_kernel_params.eps #(1,)
            latent_kl = self._latent_space_kernel(sample, mp)
            ds_kl = self._data_space_kernel(sample, mp)
            kl = ((1 - eps) * latent_kl + eps) * ds_kl
            return kl
        
    def forward(self, sample: TransformedSample):
        assert sample.deep_kernel_params is not None, "Something wrong! DeepKernelParams attribute is None!"
        kl = 0
        for mp in self.bandwidth_multipliers:
            kl += self._kernel_matrix(sample, mp)
        return kl