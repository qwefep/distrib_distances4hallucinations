import torch
import torch.nn as nn

from ..cost_function.module import CostFunction
from .discrepancy_estimate_abc import DiscrepancyEstimator

class SinkhornDivergenceModule(DiscrepancyEstimator, nn.Module):
    
    def __init__(
        self, 
        cost_function=CostFunction(), 
        L_steps=50, 
        regularize_coef=10, 
        convergence_epsilon=0, 
        log=False
    ):
        super().__init__()
        self.cost_function = cost_function
        self.L_steps = L_steps
        self.regularize_coef = regularize_coef
        self.convergence_epsilon = convergence_epsilon
        self.log = log
        
        self.sinkhorn_loss_hist = []
        self.a = None
        self.b = None
        self.kernel = None
        self.c_matrix = None
        self.coupling = None
        
    def forward(self, x, y):
        self.initialize(x, y)
        convergence_flag = False
        
        for _ in range(self.L_steps):
            prev_b = self.b
            self.sinkhorn_step()
            delta_b = self.b - prev_b
#             convergence_flag = torch.all(torch.abs(delta_b).sum(dim=1) < self.convergence_epsilon)
            convergence_flag = torch.all(torch.max(delta_b) < self.convergence_epsilon)
            if convergence_flag:
                break
            if self.log:
                loss = self.sinkhorn_loss()
                self.sinkhorn_loss_hist.append(loss)
                
        loss = self.sinkhorn_loss()
        
        if self.log:
            self.sinkhorn_loss_hist.append(loss)
            # self.sinkhorn_loss_hist = torch.stack(self.sinkhorn_loss_hist, dim=1) #(B, L_steps)
        return loss
        
    def sinkhorn_step(self):
        self.a = 1 / (torch.bmm(self.kernel, self.b) * self.prompt_len) #(B, P, 1)
        self.b = 1 / (torch.bmm(self.kernel.transpose(1, 2), self.a) * self.response_len) #(B, R, 1)
        self.step += 1
    
    def initialize(self, x, y):
        B, prompt_len, _ = x.shape
        _, response_len, _ = y.shape
        self.prompt_len = prompt_len
        self.response_len = response_len
        
        b = torch.ones(B, response_len, 1)
        self.b = b.to(x.device).type(x.dtype)
        self.c_matrix = self.cost_function(x, y) #(B, P, R)
        self.kernel = torch.exp(-self.c_matrix / self.regularize_coef) + 1e-7 #(B, P, R) 
        self.step = 0
        
    def sinkhorn_loss(self):
        self.coupling = self.a * self.kernel * self.b.transpose(1, 2) #(B, P, R)
        loss = self.c_matrix * self.coupling #(B, P, R)
        loss = loss.sum((1, 2)) #(B, )
        return loss
    
    def reset(self):
        for losses in self.sinkhorn_loss_hist:
            del losses
        self.sinkhorn_loss_hist = []
        
        del self.a
        del self.b
        del self.kernel
        del self.c_matrix
        del self.coupling
        
        self.step = 0
        self.a = None
        self.b = None
        self.kernel = None
        self.c_matrix = None
        self.coupling = None
        
        return self

    def get_discrepancies(
        self,
        x: torch.Tensor, y: torch.Tensor,
        batch_size: int = None
    ) -> torch.Tensor:
        B = len(x)
        if batch_size is None:
            batch_size = B

        discrepancies_arr = []
        for i in range(0, B, batch_size):
            x_batch = x[i: i + batch_size]
            y_batch = y[i: i + batch_size]

            discrepancies_xy = self.forward(x_batch, y_batch) #(batch_size, )
            self.reset()

            discrepancies_xx = self.forward(x_batch, x_batch) #(batch_size, )
            self.reset()

            discrepancies_yy = self.forward(y_batch, y_batch) #(batch_size, )
            self.reset()

            discrepancies = 2 * discrepancies_xy - discrepancies_xx - discrepancies_yy #(batch_size, )
            discrepancies_arr.append(discrepancies)
        discrepancies_arr = torch.hstack(discrepancies_arr) #(B, )
        return discrepancies_arr

        
class SinkhornDivergenceDualModule(DiscrepancyEstimator, nn.Module):
    
    def __init__(
        self,
        cost_function=CostFunction(),
        L_steps=2,
        regularize_coef=1e-3,
        convergence_epsilon=0,
        log=False
    ):
        
        super().__init__()
        self.cost_function = cost_function
        self.L_steps = L_steps
        self.regularize_coef = regularize_coef
        self.convergence_epsilon = convergence_epsilon
        self.log = log
        
        self.sinkhorn_loss_hist = []
        self.f = None
        self.g = None
        self.c_matrix = None
        self.coupling = None
        
    def forward(self, x, y):
        self.initialize(x, y)
        convergence_flag = False
        for _ in range(self.L_steps):
            prev_g = self.g
            self.sinkhorn_step()
            delta_g = self.g - prev_g
            convergence_flag = torch.all(torch.abs(delta_g).sum(dim=1) < self.convergence_epsilon)
            if convergence_flag:
                break
            if self.log:
                loss = self.sinkhorn_loss()
                self.sinkhorn_loss_hist.append(loss)
                
        loss = self.sinkhorn_loss()
        if self.log:
            self.sinkhorn_loss_hist.append(loss)
            # self.sinkhorn_loss_hist = torch.stack(self.sinkhorn_loss_hist, dim=1) #(B, L_steps)
        return loss
    
    def log_update_component(self, c, v):
        M = (-c + v.unsqueeze(1)) / self.regularize_coef
        return torch.log(torch.exp(M).sum(dim=-1) + 1e-9)
        
        
    def sinkhorn_step(self):
        self.f = self.regularize_coef * (torch.log(self.a) - self.log_update_component(self.c_matrix, self.g)) #(B, P)
        self.g = self.regularize_coef * (torch.log(self.b) -\
                                          self.log_update_component(self.c_matrix.transpose(1, 2), self.f)) #(B, R)
        self.step += 1
    
    def initialize(self, x, y):
        B, prompt_len, _ = x.shape
        _, response_len, _ = y.shape
        
        self.a = torch.ones(B, prompt_len, device=x.device, dtype=x.dtype) / prompt_len
        self.b = torch.ones(B, response_len, device=x.device, dtype=x.dtype) / response_len
        
        #self.g = torch.ones(B, response_len, device=x.device, dtype=x.dtype) * self.regularize_coef
        self.c_matrix = self.cost_function(x, y) #(B, P, R)
        self.g = self.c_matrix.max(dim=1)[0]
        self.step = 0
        
    def sinkhorn_loss(self):
        coupling = (-self.c_matrix + self.f.unsqueeze(-1) + self.g.unsqueeze(1)) / self.regularize_coef
        coupling = torch.exp(coupling)
        if self.log:
            self.coupling = coupling
        loss = self.c_matrix * coupling #(B, P, R)
        loss = loss.sum((1, 2)) #(B, )
        del coupling
        return loss
    
    def reset(self):
        for losses in self.sinkhorn_loss_hist:
            del losses
        self.sinkhorn_loss_hist = []
        
        del self.f
        del self.g
        del self.c_matrix
        del self.coupling
        
        self.step = 0
        self.f = None
        self.g = None
        self.c_matrix = None
        self.coupling = None
        

    def get_discrepancies(
        self,
        x: torch.Tensor, y: torch.Tensor,
        batch_size: int = None
    ) -> torch.Tensor:
        B = len(x)
        if batch_size is None:
            batch_size = B

        discrepancies_arr = []
        for i in range(0, B, batch_size):
            x_batch = x[i: i + batch_size]
            y_batch = y[i: i + batch_size]

            discrepancies_xy = self.forward(x_batch, y_batch) #(batch_size, )
            self.reset()

            discrepancies_xx = self.forward(x_batch, x_batch) #(batch_size, )
            self.reset()

            discrepancies_yy = self.forward(y_batch, y_batch) #(batch_size, )
            self.reset()

            discrepancies = 2 * discrepancies_xy - discrepancies_xx - discrepancies_yy #(batch_size, )
            discrepancies_arr.append(discrepancies)
        discrepancies_arr = torch.hstack(discrepancies_arr) #(B, )
        return discrepancies_arr

