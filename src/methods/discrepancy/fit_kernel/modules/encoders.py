import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Literal, TypedDict
from .module_abc import ModuleInput, EncoderOutput, BaseEncoder
from . import encoder_registry

@encoder_registry.register()
class RNNEncoder(BaseEncoder):
    input_dim: int
    latent_space_dim: int
    encoder_rnn_hid_dim: int
    cell_type: Literal["LSTM", "GRU"] = "GRU"
    n_layers: int = 1
    bidirectional: bool = False
    bias: bool = False

    def __init__(
        self,
        input_dim: int,
        latent_space_dim: int,
        encoder_rnn_hid_dim: int,
        cell_type: Literal["LSTM", "GRU"] = "GRU",
        n_layers: int = 1,
        bidirectional: bool = False,
        bias: bool = False
    ):
        super().__init__()

        self._config = {
            "input_dim": input_dim,
            "latent_space_dim": latent_space_dim,
            "encoder_rnn_hid_dim": encoder_rnn_hid_dim,
            "cell_type": cell_type,
            "n_layers": n_layers,
            "bidirectional": bidirectional,
            "bias": bias
        }

        self.input_dim = input_dim
        self.latent_space_dim = latent_space_dim
        self.encoder_rnn_hid_dim = encoder_rnn_hid_dim
        self.cell_type = cell_type
        self.n_layers = n_layers
        self.bidirectional = bidirectional
        self.bias = bias


        #post_init
        self.D = 2 if self.bidirectional else 1
        self._initialize_rnn()
        self.fc = nn.Linear(
            in_features=self.D*self.encoder_rnn_hid_dim, 
            out_features=self.latent_space_dim,
            bias=self.bias
        )
        self.rnn_output_layer_norm = nn.LayerNorm(self.D*self.encoder_rnn_hid_dim)

    def get_latent_space_tensor(self, t, lengths, mask):
        N_samples, _, n_sites, E = t.shape
        #t.shape = (N_samples, T_max, n_sites, E)
        t_flat = t.transpose(1, 2).reshape(N_samples * n_sites, -1, E)
        lengths_flat = lengths.reshape(N_samples * n_sites)
        packed_t = pack_padded_sequence(
            input=t_flat,
            lengths=lengths_flat,
            batch_first=True,
            enforce_sorted=False
        )
        t_rnn, _ = self.rnn(packed_t)
        padded_t, _ = pad_packed_sequence(t_rnn, batch_first=True, total_length=t_flat.shape[1])
        padded_t = self.rnn_output_layer_norm(padded_t)
        output_flat = self.fc(padded_t) # shape = (N_samples * n_sites, T_max, self.latent_space_dim)
        t_latent = output_flat.reshape(N_samples, n_sites, -1, self.latent_space_dim).transpose(1, 2)
        t_latent = t_latent * mask
        #t_latent.shape = (N_samples, T_max, n_sites, self.latent_space_dim)
        return t_latent

    def _initialize_rnn(self):
        if self.cell_type == "GRU":
            self.rnn = nn.GRU(
                input_size=self.input_dim,
                hidden_size=self.encoder_rnn_hid_dim,
                num_layers=self.n_layers,
                bidirectional=self.bidirectional,
                bias=self.bias,
                batch_first=True
            )
        elif self.cell_type == "LSTM":
            self.rnn = nn.LSTM(
                input_size=self.input_dim,
                hidden_size=self.encoder_rnn_hid_dim,
                num_layers=self.n_layers,
                bidirectional=self.bidirectional,
                bias=self.bias,
                batch_first=True
            )
        else:
            raise ValueError(f"Unsupported cell type: {self.cell_type}")