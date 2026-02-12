import torch
import torch.nn as nn
import numpy as np
from typing import Union, Literal

class PairwiseDistance(nn.Module):
    def __init__(self, p_distance: float | Literal["inf"] = 2, **kwargs):
        super().__init__()
        if p_distance == "inf":
            self.p_distance = +np.inf
        else:
            self.p_distance = p_distance
        
    def forward(self, x, y):
        #x.shape == (B, P, E)
        #y.shape == (B, R, E)
        #output.shape == (B, P, R)
        return torch.cdist(x.float(), y.float(), p=self.p_distance)
    
class CosineDistance(nn.Module):
    def __init__(self, eps=1e-8, **kwargs):
        super().__init__()
        self.eps = eps
        
    def forward(self, x, y):
        #x.shape == (B, P, E)
        #y.shape == (B, R, E)
        #output.shape == (B, P, R)
        dot_product = torch.bmm(x, y.transpose(1, 2)) #(B, P, R)
        
        x_lenght = x.square().sum(-1, keepdim=True).sqrt() #(B, P, 1)
        y_lenght = y.square().sum(-1, keepdim=True).sqrt() #(B, R, 1)
        leghts = x_lenght * y_lenght.transpose(1, 2) + self.eps #(B, P, R)     
        return 1 - dot_product / leghts