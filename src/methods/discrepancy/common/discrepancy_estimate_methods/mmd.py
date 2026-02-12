import torch
import torch.nn as nn
from ..utils import TransformedSample
from .discrepancy_estimate_abc import DiscrepancyEstimator
from typing import Literal, Iterable, Optional
from collections import defaultdict
import math

class MMD(DiscrepancyEstimator, nn.Module):
    def __init__(self, kernel, unbiased: bool = False):
        super().__init__()
        
        self.kernel = kernel
        self.unbiased = unbiased

    @staticmethod
    def get_kernel_matrix(
        sample: TransformedSample,
        kernel,
        unbiased: bool
    ): # X.shape == (B, T_X, E), Y.shape == (B, T_Y, E)
        """Calculating pairwise kernel matrix."""
        K = kernel(sample)
        T_X, T_Y = sample.prompt_len, sample.response_len
        if unbiased:
            mask = torch.eye(T_X + T_Y, device=K.device).unsqueeze(0)
            return K * (1 - mask)
            
        return K

    @staticmethod
    def _mmd_from_kernel(K: torch.Tensor, T_X: int, T_Y: int, unbiased: bool):
        if unbiased:
            XX = K[:, :T_X, :T_X].sum(axis=(-1, -2)) / (T_X * (T_X - 1))
            XY = K[:, :T_X, T_X:].mean(axis=(-1, -2))
            YY = K[:, T_X:, T_X:].sum(axis=(-1, -2)) / (T_Y * (T_Y - 1))
            return XX - 2 * XY + YY

        XX = K[:, :T_X, :T_X].mean(axis=(-1, -2))
        XY = K[:, :T_X, T_X:].mean(axis=(-1, -2))
        YY = K[:, T_X:, T_X:].mean(axis=(-1, -2))
        return XX - 2 * XY + YY

    def raw_mmd_vectorized(self, sample: TransformedSample): # X.shape == (B, T_X, E), Y.shape == (B, T_Y, E)
        T_X, T_Y = sample.prompt_len, sample.response_len

        K = self.get_kernel_matrix(sample, kernel=self.kernel, unbiased=self.unbiased)
        return self._mmd_from_kernel(K, T_X, T_Y, unbiased=self.unbiased)

    def forward(self, sample: TransformedSample):
        return self.raw_mmd(sample)

    def raw_mmd(
        self,
        sample: TransformedSample,
        batch_size: int = None
    ) -> torch.Tensor:            
        discrepancies_arr = []
        for sample_slice in sample.sliced_batches(batch_size=batch_size):
            discrepancies = self.raw_mmd_vectorized(sample_slice) #(batch_size, )
            discrepancies_arr.append(discrepancies)
            
        discrepancies_arr = torch.hstack(discrepancies_arr) #(B, )
        return discrepancies_arr

    def get_discrepancies(
        self,
        sample: TransformedSample,
        batch_size: int = None
    ) -> torch.Tensor:
        return -self.raw_mmd(sample, batch_size=batch_size)

    def witness_function_values(self, sample: TransformedSample):
        """
        Calculate witness function f(t) = E_{x~X}(k(x, t)) - E_{y~Y}(k(y, t)) for all t from X U Y.
        Returns the torch.Tensor of shape (B, T_X + T_Y).

        """
        T_X, T_Y = sample.prompt_len, sample.response_len

        K = self.get_kernel_matrix(sample, kernel=self.kernel, unbiased=False) #(B, T, T)
        normalized_constant = torch.sqrt(self._mmd_from_kernel(K, T_X, T_Y, unbiased=False)) #(B,)
        values = K[:, :T_X].mean(axis=1) - K[:, T_X:].mean(axis=1)
        return values / normalized_constant.unsqueeze(1) #(B, T_X + T_Y)
   
class BootstrappedMMD(MMD):
    def __init__(
        self,
        kernel,
        unbiased: bool = False,
        bootstrap_seed: Optional[int] = None,
        n_bootstrap_samples: int = 100,
        bootstrap_batch_size: Optional[int] = None,
        discrepancy_type: Literal["reversed p-values", "p-values", "z_score", "reversed raw", "raw"] = "reversed p-values",
        bootstrap_type: Literal["label_shuffling", "wild"] = "wild",
        weight_type: Literal["iid", "ar"] = "ar",
        iid_dist: Literal["rademacher", "normal"] = "rademacher",
        ar_rho: Optional[float] = None,
        ar_effective_length: Optional[float] = 10.0,
        ):
        """
        Parameters
        ----------
        bootstrap_seed: int | None
            Optional RNG seed for reproducibility. Default is None means no seed.
        n_bootstrap_samples: int
            Number of samples during bootstrap. Default is 100.
        bootstrap_batch_size: int | None
            Batch size for bootstrap. Bootstrap runs bootstrap_batch_size samples at a time.
            Default is None means bootstrap_batch_size = n_bootstrap_samples.
        discrepancy_type: Literal["reversed p-values", "p-values", "z_score"]
            Type of discrepancy estimation. If "reversed p-values", then score is 1 - p-values.
            If "z_score", then score is MMD normalized to the std estimated using bootstrap.
            If "p-values", then score is p-values.
            Default is "reversed p-values".
        bootstrap_type: Literal["label_shuffling", "wild"]
            Type of bootstrap method.
        weight_type: Literal["iid", "ar"]
            Approach to sampling multipliers in wild bootstrap. Uses only if bootstrap_type = "wild".
            Default is "ar".
        iid_dist: Literal["rademacher", "normal"]
            Distribution type for multipliers in wild bootstrap if weight_type = "iid".
            Uses only if if weight_type = "iid". Default is "rademacher".
        ar_rho: float | None
            Parameter in AR(1) multipliers W_t = ar_rho * W_{t-1} + sqrt(1 - ar_rho^2) * eps_t, eps_t ~ N(0,1).
            Uses only if bootstrap_type = "wild" and weight_type = "ar".
            If None, uses ar_rho = exp(-1/ar_effective_length). Default is None.
        ar_effective_length: float
            Parameter in AR(1) multipliers W_t = ar_rho * W_{t-1} + sqrt(1 - ar_rho^2) * eps_t, eps_t ~ N(0,1),
            where ar_rho = exp(-1/ar_effective_length). Uses only if bootstrap_type = "wild",
            weight_type = "ar" and ar_rho = None. Default is 10.0.
        """
        super().__init__(kernel, unbiased)
        self.bootstrap_seed = bootstrap_seed
        self.n_bootstrap_samples = n_bootstrap_samples
        self.bootstrap_batch_size = bootstrap_batch_size

        self.discrepancy_type = discrepancy_type
        self.bootstrap_type = bootstrap_type
        self.weight_type = weight_type
        self.iid_dist = iid_dist
        self.ar_rho = ar_rho
        self.ar_effective_length = ar_effective_length
        

    def _mmd_from_expanded_kernel(self, K: torch.Tensor, T_X: int, T_Y: int):
        """For bootstrap tests."""
        if self.unbiased:
            XX = K[:, :, :T_X, :T_X].sum(axis=(-1, -2)) / (T_X * (T_X - 1))
            XY = K[:, :, :T_X, T_X:].mean(axis=(-1, -2))
            YY = K[:, :, T_X:, T_X:].sum(axis=(-1, -2)) / (T_Y * (T_Y - 1))
            return XX - 2 * XY + YY

        XX = K[:, :, :T_X, :T_X].mean(axis=(-1, -2))
        XY = K[:, :, :T_X, T_X:].mean(axis=(-1, -2))
        YY = K[:, :, T_X:, T_X:].mean(axis=(-1, -2))
        return XX - 2 * XY + YY

    @staticmethod
    def get_rng(device, seed) -> torch.Generator:
        # RNG
        if seed is not None:
            torch.manual_seed(seed)
        g = torch.Generator(device=device)
        if seed is not None:
            g.manual_seed(seed)
        return g

    @torch.no_grad()
    def permutation_bootstrap_vectorized(
        self,
        sample: TransformedSample,
        n_bootstrap_samples: int = 100,
        bootstrap_batch_size: Optional[int] = None,
        return_observed_stats: bool = False,
        return_z_score: bool = False,
        return_null: bool = False,
        replace=False,
        **kwargs
    ):
        """
        Build a null for MMD via label shuffling bootstrap.

        Parameters
        ----------
            X, Y: torch.Tensor
                Tensors with shapes (B, T_X, E) and (B, T_Y, E), where E is embedding dim.
            n_bootstrap_samples: int
                Number of permutations. Default is 100.
            bootstrap_batch_size: int
                Process n_bootstrap_samples in chunks. Default is None means n_bootstrap_samples.
            return_observed_stats: bool
                If True, also return the observed MMDs (tensor of shape (B, )).
                Default is False.
            return_null: bool
                If True, also return the null distribution (tensor of shape (B, n_bootstrap_samples)).
                Default is False.

        Returns
        -------
            p_value: torch.Tensor
                Tensor p-values of shape (B, ),
                using (1 + # {bootstrapped >= obs}) / (n_bootstrap_samples + 1)
            obs: torch.Tensor
                Tensor of shape (B,) observed MMDs. Returned only if return_observed_stats=True.
            null: torch.Tensor
                Tensor of shape (B, n_bootstrap_samples) null distribution. Returned only if return_null=True.
        """
        T_X, T_Y = sample.prompt_len, sample.response_len
        B = sample.n_sites
        T = T_X + T_Y
        device = sample.device

        if bootstrap_batch_size is None:
            bootstrap_batch_size = n_bootstrap_samples
            
        # RNG
        g = self.get_rng(device, self.bootstrap_seed)
        # outputs
        ge = torch.zeros(B, device=device, dtype=torch.float32)
        pvals = torch.empty(B, device=device, dtype=torch.float32)
        if return_null or return_z_score:
            null_all = torch.empty((B, n_bootstrap_samples), device=device, dtype=torch.float32)

        #pre compute pairwise kernel matrix
        K = self.get_kernel_matrix(sample=sample, kernel=self.kernel, unbiased=self.unbiased) #(B, T, T)
        # observed statistics
        obs = self._mmd_from_kernel(K, T_X, T_Y, unbiased=self.unbiased)  # (B,)

        if replace:
            perms = torch.randint(T, (n_bootstrap_samples, T), device=device, generator=g) #(n_bootstrap_samples, T)
        else:
            perms = torch.argsort(
                torch.rand((n_bootstrap_samples, T), device=device, generator=g),
                dim=-1
            ) #(n_bootstrap_samples, T)

        for start in range(0, n_bootstrap_samples, bootstrap_batch_size):
            end = min(start + bootstrap_batch_size, n_bootstrap_samples)
            current_batch_size = end - start

            perms_actual = perms[start:end]
            perms_expanded = perms_actual.unsqueeze(0).unsqueeze(-1).expand(B, -1, -1, T)

            K_expanded = K.unsqueeze(1).expand(-1, current_batch_size, -1, -1) #(B, current_batch_size, T, T)
            K_shuffled = K_expanded.gather(
                dim=2,
                index=perms_expanded
            ).gather(
                dim=3,
                index=perms_expanded.transpose(-2, -1)
            ) #(B, current_batch_size, T, T)

            stats = self._mmd_from_expanded_kernel(K_shuffled, T_X, T_Y) #(B, current_batch_size)
            assert stats.shape == (B, current_batch_size)
            
            ge += (stats >= obs.unsqueeze(1)).sum(dim=-1).to(torch.float32)  # (B,)
            if return_null or return_z_score:
                null_all[:, start:end] = stats

            del K_shuffled
            del stats

        pvals = (ge + 1.0) / (n_bootstrap_samples + 1.0)

        res = {}
        res["p_values"] = pvals #(B,)
        if return_observed_stats:
            res["observed_stats"] = obs #(B,)
        if return_z_score:
            std = null_all.std(axis=-1)
            z_score = obs / (std + 1e-6)
            res["z_score"] = z_score
        if return_null:
            res["null"] = null_all #(B, n_bootstrap_samples)
        return res

    def permutation_bootstrap(
        self,
        sample: TransformedSample,
        batch_size: Optional[int] = None,
        n_bootstrap_samples: int = 100,
        bootstrap_batch_size: Optional[int] = None,
        return_z_score: bool = False,
        return_observed_stats: bool = False,
        return_null: bool = False
    ):
        batch_results = defaultdict(list)
        result = {}

        for sample_slice in sample.sliced_batches(batch_size=batch_size):
            batch_result = self.permutation_bootstrap_vectorized(
                sample=sample_slice,
                n_bootstrap_samples=n_bootstrap_samples,
                bootstrap_batch_size=bootstrap_batch_size,
                return_observed_stats=return_observed_stats,
                return_z_score=return_z_score,
                return_null=return_null
            )
            for name, t in batch_result.items():
                batch_results[name].append(t)
        for name, arr in batch_results.items():
            result[name] = torch.cat(arr, dim=0)
        return result
    
    @staticmethod
    def _iid_weights(
        shape,  # (B, n_bootstrap_samples, T)
        distribution_type: Literal["rademacher", "normal"],
        device,
        generator: Optional[torch.Generator] = None,
        dtype=torch.float32
    ):
        if distribution_type == "rademacher":
            w = (torch.randint(0, 2, shape, device=device, generator=generator) * 2 - 1).to(dtype)
        elif distribution_type == "normal":
            w = torch.randn(shape, device=device, generator=generator, dtype=dtype)
        else:
            raise ValueError(f"Unknown iid distribution type: {distribution_type}")
        return w - w.mean(dim=(-1), keepdims=True)
    
    @staticmethod
    def _ar1_weights(
        shape,  # (B, n_bootstrap_samples, T)
        device,
        generator: Optional[torch.Generator] = None,
        rho: Optional[float] = None,
        effective_length: Optional[float] = 10.0,
        dtype=torch.float32,
    ):
        """
        AR(1): W_t = rho * W_{t-1} + sqrt(1 - rho^2) * eps_t, eps_t ~ N(0,1)
        If rho is None, uses rho = exp(-1/ell).
        """
        B, n_bootstrap_samples, T = shape
        if rho is None:
            if effective_length is None or effective_length <= 0:
                raise ValueError(f"If rho is None, effective_length should be passed and positive. effective_length: {effective_length}")
            rho = math.exp(-1.0 / float(effective_length))
        sigma = math.sqrt(1.0 - rho * rho)

        w = torch.empty((B, n_bootstrap_samples, T), device=device, dtype=dtype)
        # Start at stationarity
        w[..., 0] = torch.randn((B, n_bootstrap_samples), device=device, generator=generator, dtype=dtype)
        eps = torch.randn((B, n_bootstrap_samples, T - 1), device=device, generator=generator, dtype=dtype)
        for t in range(1, T):
            w[..., t] = rho * w[..., t - 1] + sigma * eps[..., t - 1]
        return w - w.mean(dim=(-1), keepdims=True) #(B, n_bootstrap_samples, T)
    
    @staticmethod
    def _quadforms_from_blocks_matmul(
        wX: torch.Tensor,  # (B, n_bootstrap_samples, T_X)
        wY: torch.Tensor,  # (B, n_bootstrap_samples, T_Y)
        Kxx: torch.Tensor, # (B, T_X, T_X)
        Kxy: torch.Tensor, # (B, T_X, T_Y)
        Kyy: torch.Tensor, # (B, T_Y, T_Y)
    ):
        n_boot = wX.shape[1]
        qxx = torch.sum(torch.matmul(wX, Kxx) * wX, dim=-1)
        qxy = torch.sum(torch.matmul(wX, Kxy) * wY, dim=-1)
        qyy = torch.sum(torch.matmul(wY, Kyy) * wY, dim=-1)
        return qxx, qxy, qyy
    
    @torch.no_grad()
    def wild_bootstrap_vectorized(
        self,
        sample: TransformedSample,
        n_bootstrap_samples: int = 100,
        bootstrap_batch_size: Optional[int] = None,
        weight_type: Literal["iid", "ar"] = "iid",
        iid_dist: Literal["rademacher", "normal"] = "rademacher",
        ar_rho: Optional[float] = None,
        ar_effective_length: Optional[float] = 10.0,
        return_z_score: bool = False,
        return_observed_stats: bool = False,
        return_null: bool = False,
        **kwargs
    ):
        T_X, T_Y = sample.prompt_len, sample.response_len
        B = sample.n_sites
        T = T_X + T_Y
        device = sample.device

        if bootstrap_batch_size is None:
            bootstrap_batch_size = n_bootstrap_samples

        # RNG
        g = self.get_rng(device, self.bootstrap_seed)

        ge = torch.zeros(B, device=device, dtype=torch.float32)
        if return_null or return_z_score:
            null_all = torch.empty((B, n_bootstrap_samples), device=device, dtype=torch.float32)

        # observed statistics
        K_full = self.get_kernel_matrix(sample=sample, kernel=self.kernel, unbiased=self.unbiased) #(B, T, T)
        obs = self._mmd_from_kernel(K_full, T_X, T_Y, unbiased=self.unbiased) #(B,)

        Kxx = K_full[:, :T_X, :T_X].contiguous()
        Kxy = K_full[:, :T_X, T_X:].contiguous()
        Kyy = K_full[:, T_X:, T_X:].contiguous()

        # denominators
        if self.unbiased:
            denom_x = T_X * (T_X - 1)
            denom_y = T_Y * (T_Y - 1)
        else:
            denom_x = T_X * T_X
            denom_y = T_Y * T_Y
        denom_xy = T_X * T_Y

        for start in range(0, n_bootstrap_samples, bootstrap_batch_size):
            end = min(start + bootstrap_batch_size, n_bootstrap_samples)
            current_batch_size = end - start

            # weights
            if weight_type == "iid":
                #wX = self._iid_weights((B, current_batch_size, T_X), iid_dist, device, generator=g)
                #wY = self._iid_weights((B, current_batch_size, T_Y), iid_dist, device, generator=g)
                w = self._iid_weights((B, current_batch_size, T_X + T_Y), iid_dist, device, generator=g)
                wX = w[..., :T_X]
                wY = w[..., T_X:]
            else:
                w = self._ar1_weights(
                    (B, current_batch_size, T_X + T_Y),
                    device,
                    generator=g,
                    rho=ar_rho,
                    effective_length=ar_effective_length
                )
                wX = w[..., :T_X]
                wY = w[..., T_X:]
            
            # quadratic forms
            qxx, qxy, qyy = self._quadforms_from_blocks_matmul(wX, wY, Kxx, Kxy, Kyy)
            stats = qxx / denom_x - 2.0 * (qxy / denom_xy) + qyy / denom_y  # (B, current_batch_size)

            ge += (stats >= obs.unsqueeze(1)).sum(dim=-1).to(torch.float32)
            if return_null or return_z_score:
                null_all[:, start:end] = stats

            del wX, wY, stats

        pvals = (ge + 1.0) / (n_bootstrap_samples + 1.0)
        res = {"p_values": pvals}
        if return_observed_stats:
            res["observed_stats"] = obs
        if return_z_score:
            std = null_all.std(axis=-1)
            z_score = obs / (std + 1e-6)
            res["z_score"] = z_score
        if return_null:
            res["null"] = null_all
        return res

    def wild_bootstrap(
        self,
        sample: TransformedSample,
        batch_size: Optional[int] = None,
        n_bootstrap_samples: int = 100,
        bootstrap_batch_size: Optional[int] = None,
        weight_type: Literal["iid", "ar"] = "iid",
        iid_dist: Literal["rademacher", "normal", "mammen", "webb"] = "rademacher",
        ar_rho: Optional[float] = None,
        ar_effective_length: Optional[float] = 10.0,
        return_z_score: bool = False,
        return_observed_stats: bool = False,
        return_null: bool = False
    ):
        
        batch_results = defaultdict(list)
        result = {}

        for sample_slice in sample.sliced_batches(batch_size=batch_size):
            batch_result = self.wild_bootstrap_vectorized(
                sample=sample_slice,
                n_bootstrap_samples=n_bootstrap_samples,
                bootstrap_batch_size=bootstrap_batch_size,
                weight_type=weight_type,
                iid_dist=iid_dist,
                ar_rho=ar_rho,
                ar_effective_length=ar_effective_length,
                return_z_score=return_z_score,
                return_observed_stats=return_observed_stats,
                return_null=return_null
            )
            for name, t in batch_result.items():
                batch_results[name].append(t)
        for name, arr in batch_results.items():
            result[name] = torch.cat(arr, dim=0)
        return result

    def get_discrepancies(
        self,
        sample: TransformedSample,
        batch_size: int = None
    ) -> torch.Tensor:
        if self.discrepancy_type == "raw":
            return self.raw_mmd(sample, batch_size=batch_size)
        if self.discrepancy_type == "reversed raw":
            return 1 - self.raw_mmd(sample, batch_size=batch_size)
        if self.discrepancy_type == "z_asym":
            return self.asymptotic_normalized_mmd(sample, batch_size=batch_size)

        return_z_score = False
        if self.discrepancy_type == "z_score":
            return_z_score = True

        if self.bootstrap_type == "label_shuffling":
            bootstrap_out = self.permutation_bootstrap(
                sample=sample,
                batch_size=batch_size,
                n_bootstrap_samples=self.n_bootstrap_samples,
                bootstrap_batch_size=self.bootstrap_batch_size,
                return_observed_stats=False,
                return_z_score=return_z_score,
                return_null=False
            )
        elif self.bootstrap_type == "wild":
            bootstrap_out = self.wild_bootstrap(
                sample=sample,
                batch_size=batch_size,
                n_bootstrap_samples=self.n_bootstrap_samples,
                bootstrap_batch_size=self.bootstrap_batch_size,
                weight_type=self.weight_type,
                iid_dist=self.iid_dist,
                ar_rho=self.ar_rho,
                ar_effective_length=self.ar_effective_length,
                return_z_score=return_z_score,
                return_observed_stats=False,
                return_null=False
            )

        if self.discrepancy_type == "z_score":
            discrepancies = bootstrap_out["z_score"]
        elif self.discrepancy_type == "reversed p-values":
            discrepancies = 1 - bootstrap_out["p_values"]
        elif self.discrepancy_type == "p-values":
            discrepancies = bootstrap_out["p_values"]
        return discrepancies

    def asym_mmd_std_under_alt(
        self,
        K: torch.Tensor,
        T_X: int
    ):
        """
        Estimation of asymptotic std for unbiased MMD under the alternative,
        using the leave-one-out plug-in estimation method.
        Parameters
        ----------
        K: torch.Tensor
            Tensor of shape (B, T_X + T_Y, T_X + T_Y) with pairwise kernel values with zero diagonals.
        T_X: int
            Length of X.
        
        Returns
        -------
        torch.Tensor
            Tensor of shape (B, ) with variances of MMD's.
        """
        T_Y = K.shape[1] - T_X
        Kxx = K[:, :T_X, :T_X].contiguous()
        Kxy = K[:, :T_X, T_X:].contiguous()
        Kyy = K[:, T_X:, T_X:].contiguous()
        
        #loo witness functions
        eta_x = Kxx.sum(axis=-1) / (T_X - 1) - Kxy.mean(axis=-1) # (B, T_X)
        eta_y = Kyy.sum(axis=-1) / (T_Y - 1) - Kxy.mean(axis=1) # (B, T_Y)
        
        var_10 = torch.var(eta_x, dim=1) #with Bessel correction
        var_01 = torch.var(eta_y, dim=1) #with Bessel correction
        
        std = 2 * torch.sqrt(var_10 / T_X + var_01 / T_Y) + 1e-7
        return std
    
    def asymptotic_normalized_mmd_vectorized(self, sample: TransformedSample):
        T_X, T_Y = sample.prompt_len, sample.response_len
        K = self.get_kernel_matrix(sample, kernel=self.kernel, unbiased=True)
        mmd_unbiased = self._mmd_from_kernel(K=K, T_X=T_X, T_Y=T_Y, unbiased=True)
        std = self.asym_mmd_std_under_alt(K=K, T_X=T_X)
        return mmd_unbiased / std

    def asymptotic_normalized_mmd(
        self,
        sample: TransformedSample,
        batch_size: Optional[int] = None
    ):
        discrepancies_arr = []
        for sample_slice in sample.sliced_batches(batch_size=batch_size):
            discrepancies = self.asymptotic_normalized_mmd_vectorized(sample_slice) #(batch_size, )
            discrepancies_arr.append(discrepancies)
            
        discrepancies_arr = torch.hstack(discrepancies_arr) #(B, )
        return discrepancies_arr