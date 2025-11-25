import torch
import torch.nn as nn
from ..cost_function.module import CostFunction
from typing import Literal, Optional

class CostKernel(nn.Module):
    def __init__(self, cost_function: CostFunction):
        super().__init__()
        self.cost_function = cost_function

    def forward(self, X_Y): # X_Y.shape == (B, T, E)
        return -self.cost_function(X_Y, X_Y)

class RBFKernel(nn.Module):
    def __init__(
        self,
        n_kernels: int = 1,
        mul_factor: float = 2.0,
        bandwidth: float | None = None,
        bandwidth_heuristic: Literal["mean", "median"] = "median",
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
        self.bandwidth_multipliers = mul_factor ** (torch.arange(n_kernels) - n_kernels // 2).to(float)
        self.bandwidth = bandwidth
        if bandwidth_heuristic not in ["mean", "median"]:
            raise ValueError(
                f"Unsupported bandwidth heuristic: {bandwidth_heuristic}. Must be 'mean' or 'median'."
                )
        self.bandwidth_heuristic = bandwidth_heuristic
        self.p_norm_distance = p_norm_distance

    def get_bandwidth(self, distances: torch.Tensor):
        if self.bandwidth is not None:
            return self.bandwidth

        T = distances.shape[1]
        if self.bandwidth_heuristic == "mean":
            bandwith = distances.detach().sum(axis=(-1, -2)) / (T**2 - T)
        elif self.bandwidth_heuristic == "median":
            triu_indices = torch.triu_indices(T, T, offset=1)
            bandwith = torch.median(distances[:, triu_indices[0], triu_indices[1]], dim=1).values.detach()
        return bandwith.view(-1, 1, 1)
            
    def forward(self, X_Y): # X_Y.shape == (B, T, E), pooled samples from both groups X and Y.
        distances = torch.cdist(X_Y, X_Y, p=self.p_norm_distance) ** self.p_norm_distance # (B, T, T)
        bandwidth = self.get_bandwidth(distances)
        kl = 0
        for mp in self.bandwidth_multipliers:
            kl += torch.exp(-distances / (mp * bandwidth))
        return kl # (B, T_X, T_Y)