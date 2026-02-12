import torch
import torch.nn as nn
from typing import Literal

from .distances import PairwiseDistance, CosineDistance

class CostFunction(nn.Module):
    def __init__(
        self,
        cost_function_exponent: float = 2, 
        distance_type: Literal["l_norm"] | Literal["cosine"] = "l_norm",
        p_distance: float | Literal["inf"] = 2
    ):
        super().__init__()
        self.cost_function_exponent = cost_function_exponent
        self.distance_type = distance_type
        self.p_distance = p_distance
        
        self.set_distance_func()
    
    def forward(self, x, y):
        output = self.distance_func(x, y)
        output = torch.pow(output, self.cost_function_exponent)
        return output
        
    def set_distance_func(self):
        if self.distance_type == "l_norm":
            self.distance_func = PairwiseDistance(p_distance=self.p_distance)
        elif self.distance_type == "cosine":
            self.distance_func = CosineDistance()
        else:
            raise ValueError(f'Unsupported distance type: {self.distance_type}')