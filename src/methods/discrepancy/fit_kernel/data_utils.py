from ..common.utils import TransformedSample
from typing import List, Callable, TypedDict

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

class DataloaderOutput(TypedDict):
    prompts: list[str]
    responses: list[str]
    padded_hidden_states_prompts: torch.Tensor
    padded_hidden_states_responses: torch.Tensor
    prompt_lengths: torch.Tensor
    response_lengths: torch.Tensor
    prompt_mask: torch.Tensor
    response_mask: torch.Tensor
    targets: torch.Tensor

class DiscrepancyDataset(Dataset):
    def __init__(
        self,
        X_tranformed: list[TransformedSample],
        targets: List[int],
        n_sites: int = -1
    ):
        self.X_tranformed = X_tranformed
        self.targets = targets

        if n_sites == -1:
            self.n_sites = len(X_tranformed[0]["prompt_hidden_states"])
        else:
            self.n_sites = n_sites
    
    def __len__(self):
        return len(self.X_tranformed)

    def __getitem__(self, idx):
        x = self.X_tranformed[idx]

        x["prompt_hidden_states"] = x["prompt_hidden_states"][:self.n_sites]
        x["response_hidden_states"] = x["response_hidden_states"][:self.n_sites]
        # x = self.sample_processing(x)

        target = self.targets[idx]
        return x, target

    # def sample_process(self, x: TransformedSample) -> tuple(torch.Tensor, torch.Tensor):
        

    #     return self.sample_processing(x)
    @staticmethod
    def create_mask(max_len, lengths: torch.Tensor) -> torch.Tensor:
        N_samples, n_sites = lengths.shape

        range_tensor = torch.arange(max_len).expand(N_samples, n_sites, max_len)
        mask = (range_tensor < lengths.unsqueeze(2))
        mask = mask.transpose(1, 2).unsqueeze(3) #(N_samples, max_len, n_sites, 1)
        return mask


    def collate_fn(self, batch) -> DataloaderOutput:
        X, y = zip(*batch)
        prompts = [x["prompt"] for x in X]
        responses = [x["response"] for x in X]
        
        hidden_states_prompts = [x["prompt_hidden_states"] for x in X]
        hidden_states_responses = [x["response_hidden_states"] for x in X]

        
        
        padded_hidden_states_prompts = pad_sequence(
            [hidden.transpose(0, 1) for hidden in hidden_states_prompts],
            batch_first=True
        ) # shape = (N_samples, P_max, self.n_sites, E)

        padded_hidden_states_responses = pad_sequence(
            [hidden.transpose(0, 1) for hidden in hidden_states_responses],
            batch_first=True
        ) # shape = (N_samples, R_max, self.n_sites, E)


        prompt_lengths = torch.tensor(
            [[hidden.shape[1]] * self.n_sites for hidden in hidden_states_prompts],
            dtype=torch.long
            ) # tensor with shape (N_samples, self.n_sites)
        response_lengths = torch.tensor(
            [[hidden.shape[1]] * self.n_sites for hidden in hidden_states_responses],
            dtype=torch.long
            ) # tensor with shape (N_samples, self.n_sites)

        res_batch = {
            "prompts": prompts,
            "responses": responses,
            "padded_hidden_states_prompts": padded_hidden_states_prompts,
            "padded_hidden_states_responses": padded_hidden_states_responses,
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "prompt_mask": self.create_mask(padded_hidden_states_prompts.shape[1], prompt_lengths),
            "response_mask": self.create_mask(padded_hidden_states_responses.shape[1], response_lengths),
            "targets": torch.tensor(y, dtype=torch.long)
        }

        return res_batch




        


        
        
    
    



