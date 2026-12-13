import torch
from torch import nn

from src.utils import get_activation


class DecoderLayer(nn.Module):
    """Sequence-first causal decoder block."""

    def __init__(self, d_model, n_heads, dim_feedforward=None, dropout=0.1,
                 activation="gelu", layer_norm_eps=1e-5, norm_first=False,
                 bias=True, *, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        dim_feedforward = 4 * d_model if dim_feedforward is None else dim_feedforward
        self.norm_first = norm_first
        self.ln_1 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.self_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, bias=bias, **factory_kwargs
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.ln_2 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs),
            get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs),
            nn.Dropout(dropout),
        )

    def forward(self, x, *, tgt_mask=None, tgt_key_padding_mask=None):
        """Accept (sequence, batch, features); default self-attention is causal."""
        if tgt_mask is None:
            tgt_mask = torch.ones(x.size(0), x.size(0), dtype=torch.bool,
                                  device=x.device).triu(diagonal=1)
        query = self.ln_1(x) if self.norm_first else x
        attention, _ = self.self_attention(
            query, query, query, attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask, need_weights=False,
        )
        x = x + self.attention_dropout(attention)
        if not self.norm_first:
            x = self.ln_1(x)
        if self.norm_first:
            return x + self.mlp(self.ln_2(x))
        return self.ln_2(x + self.mlp(x))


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
            DecoderLayer(d_model, n_heads, dim_feedforward=dim_feedforward,
                         dropout=dropout, activation=activation, norm_first=norm_first)
            for _ in range(n_decoder_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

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
            x = layer(x)
        return self.lm_head(self.final_norm(x)).transpose(0, 1)

