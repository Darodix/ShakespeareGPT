import copy
import torch
from torch import nn
from utils import get_activation


class Transformer(nn.Module):
    """Standalone encoder–decoder language model with shared embeddings.

    Token inputs and logits are batch-first for the training API. The encoder
    and decoder stacks use (sequence, batch, features). Both self-attention and
    cross-attention are causal to avoid revealing future next-token targets.
    """

    def __init__(self, vocab_size, block_size=128, d_model=128, n_heads=4,
                 n_decoder_layers=1, dropout=0.1, activation="gelu",
                 dim_feedforward=None, n_encoder_layers=1, bias=True,
                 norm_first=False, layer_norm_eps=1e-5, device=None, dtype=None):

        super().__init__()
        if vocab_size <= 0 or block_size <= 0:
            raise ValueError("vocab_size and block_size must be positive")
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("d_model must be positive and divisible by positive n_heads")
        for name, count in (("n_encoder_layers", n_encoder_layers),
                            ("n_decoder_layers", n_decoder_layers)):
            if not isinstance(count, int) or count < 1:
                raise ValueError(f"{name} must be a positive integer")
        factory_kwargs = {"device": device, "dtype": dtype}
        self.block_size = block_size

        self.n_encoder_layers = n_encoder_layers
        self.n_decoder_layers = n_decoder_layers

        self.token_embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)
        self.position_embedding = nn.Embedding(block_size, d_model, **factory_kwargs)
        self.embedding_dropout = nn.Dropout(dropout)
        layer_kwargs = dict(dim_feedforward=dim_feedforward, dropout=dropout,
                            activation=activation, layer_norm_eps=layer_norm_eps,
                            norm_first=norm_first, bias=bias, **factory_kwargs)

        self.encoder = Encoder(
            EncoderLayer(d_model, n_heads, **layer_kwargs), n_encoder_layers,
            nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs),
        )

        self.decoder = Decoder(
            DecoderLayer(d_model, n_heads, cross_attention=True, **layer_kwargs),
            n_decoder_layers,
            nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs),
        )

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, **factory_kwargs)

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError("x must have shape (batch_size, sequence_length)")
        sequence_length = x.size(1)
        if not 1 <= sequence_length <= self.block_size:
            raise ValueError("sequence_length must be between 1 and block_size")

        positions = torch.arange(sequence_length, device=x.device)

        embeddings = (self.token_embedding(x) + self.position_embedding(positions)).transpose(0, 1)

        causal_mask = torch.ones(
            sequence_length, sequence_length, dtype=torch.bool, device=x.device,
        ).triu(diagonal=1)

        memory = self.encoder(self.embedding_dropout(embeddings),
                              mask=causal_mask
                              )

        decoded = self.decoder(self.embedding_dropout(embeddings),
                               memory,
                               tgt_mask=causal_mask,
                               memory_mask=causal_mask
                               )
        return self.lm_head(decoded).transpose(0, 1)


class DecoderLayer(nn.Module):
    """Sequence-first causal decoder block with optional encoder attention."""

    def __init__(self, d_model, n_heads, dim_feedforward=None, dropout=0.1,
                 activation="gelu", layer_norm_eps=1e-5, norm_first=False,
                 bias=True, *, cross_attention=False, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        dim_feedforward = 4 * d_model if dim_feedforward is None else dim_feedforward
        self.norm_first = norm_first
        self.ln_1 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.self_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, bias=bias, **factory_kwargs
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.cross_attention = None
        if cross_attention:
            self.cross_norm = nn.LayerNorm(
                d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs
            )
            self.cross_attention = nn.MultiheadAttention(
                d_model, n_heads, dropout=dropout, bias=bias, **factory_kwargs
            )
            self.cross_dropout = nn.Dropout(dropout)
        self.ln_2 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs),
            get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs),
            nn.Dropout(dropout),
        )

    def forward(self, x, memory=None, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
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
        if self.cross_attention is not None:
            if memory is None:
                raise ValueError("This decoder block requires encoder memory")
            query = self.cross_norm(x) if self.norm_first else x
            attention, _ = self.cross_attention(
                query, memory, memory, attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask, need_weights=False,
            )
            x = x + self.cross_dropout(attention)
            if not self.norm_first:
                x = self.cross_norm(x)
        if self.norm_first:
            return x + self.mlp(self.ln_2(x))
        return self.ln_2(x + self.mlp(x))


class EncoderLayer(nn.Module):
    """Sequence-first encoder block with optional attention and padding masks."""

    def __init__(self, d_model, n_heads, dim_feedforward=None, dropout=0.1,
                 activation="gelu", layer_norm_eps=1e-5, norm_first=False,
                 bias=True, device=None, dtype=None):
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

    def forward(self, x, attn_mask=None, src_key_padding_mask=None):
        query = self.ln_1(x) if self.norm_first else x
        attention, _ = self.self_attention(
            query, query, query, attn_mask=attn_mask,
            key_padding_mask=src_key_padding_mask, need_weights=False,
        )
        x = x + self.attention_dropout(attention)
        if self.norm_first:
            return x + self.mlp(self.ln_2(x))
        x = self.ln_1(x)
        return self.ln_2(x + self.mlp(x))


class Encoder(nn.Module):
    """Stack independent copies of an encoder layer and an optional final norm."""

    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, mask=None, src_key_padding_mask=None):
        for layer in self.layers:
            src = layer(src, attn_mask=mask, src_key_padding_mask=src_key_padding_mask)
        return self.norm(src) if self.norm is not None else src


class Decoder(nn.Module):
    """Stack independent decoder layers using shared encoder memory."""

    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, tgt, memory=None, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        for layer in self.layers:
            tgt = layer(tgt, memory=memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
                        tgt_key_padding_mask=tgt_key_padding_mask,
                        memory_key_padding_mask=memory_key_padding_mask)
        return self.norm(tgt) if self.norm is not None else tgt
