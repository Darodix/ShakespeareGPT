from torch import nn


def get_activation(name):
    activations = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}
    if name not in activations:
        raise ValueError(f"activation must be one of {tuple(activations)}, got {name!r}")
    return activations[name]()