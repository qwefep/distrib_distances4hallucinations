from abc import ABC, abstractmethod
import torch
from ..utils import TransformedSample
class DiscrepancyEstimator(ABC):

    @abstractmethod
    def get_discrepancies(
        self,
        sample: TransformedSample,
        **kwargs
    ) -> torch.Tensor:
        """Calculation of discrepancies between prompt and response.

        Parameters
        ----------
        sample: TransformedSample
            An instance transformed the prompt and response pair. Contains hidden prompt and response states.
            
        Returns
        -------
        torch.Tensor
            Estimates of discrepancies between corresponding sample distributions, tensor of size (B, ).

        """
        pass