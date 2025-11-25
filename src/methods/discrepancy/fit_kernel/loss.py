import torch
import torch.nn as nn
from .modules.module_abc import ModuleInput, EncoderOutput, ModuleOutput
from dataclasses import dataclass

@dataclass
class DiscrepancyLoss:
    """Class for calculating loss: 
    Loss(Prompt, Response, y) = alpha * (1 - y) * HS(P_enc, R_enc) - y * HS(P_enc, R_enc) + 
    + beta * Reconstruction_loss_{t \in Prompt, Response}(t, Decoder o Encoder (t)),
    where HS is a hallucination score.

    Parameters
    ----------
    alpha: Optional[float]
    beta: Optional[float]
    add_reconstruction_component: Optional[bool]
        Flag indicating if Reconstruction loss should be added from the formula above. Default is True.
     
    """
    alpha: float = 1
    beta: float = 1

    def reconstruction_loss(self, gt_samples: ModuleInput, enc_dec_samples: ModuleInput):
        gt_prompts = gt_samples["padded_hidden_states_prompts"]
        gt_responses = gt_samples["padded_hidden_states_responses"]

        enc_dec_prompts = enc_dec_samples["padded_hidden_states_prompts"]
        enc_dec_responses = enc_dec_samples["padded_hidden_states_responses"]

        prompt_lengths = gt_samples["prompt_lengths"].to(gt_prompts.dtype)
        response_lengths = gt_samples["response_lengths"].to(gt_prompts.dtype)

        prompt_loss = torch.sum(torch.pow(gt_prompts - enc_dec_prompts, 2))
        response_loss = torch.sum(torch.pow(gt_responses - enc_dec_responses, 2))

        prompt_effective_len = prompt_lengths.float().sum()
        response_effective_len = response_lengths.float().sum()
        effective_len = prompt_effective_len + response_effective_len

        loss = (prompt_loss + response_loss) / effective_len
        return loss
        
    
    def hallu_sep_term(self, scores: torch.Tensor, y: torch.tensor):
        neg_component = torch.sum(scores[y == 0])
        pos_component = torch.sum(scores[y == 1])
        return (self.alpha * neg_component - pos_component) / len(scores), neg_component, pos_component


    def final_loss(
        self, 
        gt_samples: ModuleInput, 
        enc_dec_samples: ModuleInput, 
        scores: torch.Tensor, 
        y: torch.tensor
    ):
        hallu_sep_term, neg_component, pos_component = self.hallu_sep_term(scores, y)
        rec_loss = self.reconstruction_loss(gt_samples, enc_dec_samples)

        loss = hallu_sep_term + self.beta * rec_loss

        res = {
            "total_loss": loss,
            "hallu_sep_term": hallu_sep_term,
            "rec_loss": rec_loss,
            "neg_component": neg_component,
            "pos_component": pos_component
        }
        return res
        
