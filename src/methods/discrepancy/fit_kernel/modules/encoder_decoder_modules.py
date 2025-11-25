import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Literal, TypedDict
from dataclasses import dataclass
from .module_abc import ModuleInput, EncoderOutput, ModuleOutput, EncoderDecoderModule
from .encoders import RNNEncoder
from .decoders import RNNDecoder


class RNNModule(EncoderDecoderModule):
    data_space_dim: int
    latent_space_dim: int
    encoder_rnn_hid_dim: int
    decoder_rnn_hid_dim: int = None
    cell_type: Literal["LSTM", "GRU"] = "GRU"
    n_layers: int = 1
    bidirectional:bool = False
    bias: bool = False
    

    def __init__(
        self,
        data_space_dim: int,
        latent_space_dim: int,
        encoder_rnn_hid_dim: int,
        decoder_rnn_hid_dim: int = None,
        cell_type: Literal["LSTM", "GRU"] = "GRU",
        n_layers: int = 1,
        bidirectional: bool = False,
        bias: bool = False
    ):

        self.data_space_dim = data_space_dim
        self.latent_space_dim = latent_space_dim
        self.encoder_rnn_hid_dim = encoder_rnn_hid_dim
        self.decoder_rnn_hid_dim = decoder_rnn_hid_dim
        self.cell_type = cell_type
        self.n_layers = n_layers
        self.bidirectional = bidirectional
        self.bias = bias

        #post_init
        encoder = RNNEncoder(
            input_dim=self.data_space_dim,
            latent_space_dim=self.latent_space_dim,
            encoder_rnn_hid_dim=self.encoder_rnn_hid_dim,
            cell_type=self.cell_type,
            n_layers=self.n_layers,
            bidirectional=self.bidirectional,
            bias=self.bias
        )
        decoder = RNNDecoder(
            latent_space_dim=self.latent_space_dim,
            decoder_rnn_hid_dim=self.decoder_rnn_hid_dim,
            output_dim=self.data_space_dim,
            cell_type=self.cell_type,
            n_layers=self.n_layers,
            bidirectional=self.bidirectional,
            bias=self.bias
        )
        super().__init__(encoder=encoder, decoder=decoder)
        self.encoder = encoder
        self.decoder = decoder

