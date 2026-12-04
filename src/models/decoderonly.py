import torch
from torch import nn

from .transformer import DecoderLayer
from ..utils import get_activation


class ShakeSpeareGPT_DecoderOnly(nn.Module):
    """Character language model with decoder layer(s) only.

    Inputs are token IDs of shape (B, N); outputs are raw logits of shape
    (B, N, vocab_size), suitable for cross-entropy with next-character targets.
    """

    def __init__(self, vocab_size, block_size=128, d_model=128, n_heads=4, n_decoder_layers=1,
                 dropout=0.1, activation="gelu", dim_feedforward=None, norm_first=False):
        super().__init__()
        if vocab_size <= 0 or block_size <= 0:
            raise ValueError("vocab_size and block_size must be positive")
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("d_model must be positive and divisible by positive n_heads")

        if not isinstance(n_decoder_layers, int) or n_decoder_layers < 1:
            raise ValueError("n_decoder_layers must be a positive integer")

        self.block_size = block_size
        self.n_decoder_layers = n_decoder_layers
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.embedding_dropout = nn.Dropout(dropout)
        self.norm_first = norm_first
        self.decoder = nn.ModuleList([
            self._make_layer(d_model, n_heads, dropout, activation, dim_feedforward)
            for _ in range(n_decoder_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def _make_layer(self, d_model, n_heads, dropout, activation, dim_feedforward):
        return DecoderLayer(d_model, n_heads, dim_feedforward=dim_feedforward,
                            dropout=dropout, activation=activation,norm_first=self.norm_first)

    def _apply_layer(self, layer, x):
        return layer(x)

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError("x must have shape (batch_size, sequence_length)")
        sequence_length = x.size(1)
        if not 1 <= sequence_length <= self.block_size:
            raise ValueError("sequence_length must be between 1 and block_size")

        positions = torch.arange(sequence_length, device=x.device)
        x = self.token_embedding(x) + self.position_embedding(positions)
        x = self.embedding_dropout(x).transpose(0, 1)
        for layer in self.decoder:
            x = self._apply_layer(layer, x)
        return self.lm_head(self.final_norm(x)).transpose(0, 1)

