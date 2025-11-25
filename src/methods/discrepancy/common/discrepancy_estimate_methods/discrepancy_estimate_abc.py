from abc import ABC, abstractmethod
import torch

class DiscrepancyEstimator(ABC):

    @abstractmethod
    def get_discrepancies(
        self,
        x: torch.Tensor, y: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """Calculation of discrepancies between samples x and y.

        Parameters
        ----------
        x: torch.Tensor
            The first collection of B samples of size P, a tensor of size (B, P, E),
            where E is the dimension of hidden states.
        y: torch.Tensor
            The second collection of B samples of size R, a tensor of size (B, R, E),
            where E is the dimension of hidden states.

        Returns
        -------
        torch.Tensor
            Estimates of discrepancies between corresponding sample distributions, tensor of size (B, ).

        """
        pass