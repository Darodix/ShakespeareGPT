import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class CharDataset(Dataset):
    """
    Emits character sequences and their next-character targets.

    ``config.block_size`` sets the sequence length. A DataLoader can stack
    samples into batches of shape (batch_size, block_size).

    Adapted from "https://github.com/karpathy/minGPT".
    """

    def __init__(self, config, data):
        if not isinstance(data, str):
            raise TypeError("data must be a string")
        if isinstance(config.block_size, bool) or not isinstance(config.block_size, int):
            raise TypeError("config.block_size must be an integer")
        if config.block_size <= 0:
            raise ValueError("config.block_size must be positive")

        self.config = config
        self.data = data
        self.block_size = config.block_size
        chars = sorted(set(data))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def get_vocab_size(self):
        return self.vocab_size

    def get_block_size(self):
        return self.block_size

    def __len__(self):
        # Each complete sample needs one extra character for its last target.
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError("dataset index out of range")

        chunk = self.data[idx : idx + self.block_size + 1]
        tokens = torch.tensor([self.stoi[ch] for ch in chunk], dtype=torch.long)
        return tokens[:-1], tokens[1:]


class TokenDataset(Dataset):
    """Pre-encoded token windows; targets are shifted by exactly one token."""

    def __init__(self, token_ids, block_size):
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError("dataset index out of range")
        chunk = self.data[idx:idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def prepare_datasets(text, block_size, tokenizer_type="char", vocab_size=1024):
    """Split raw text first; learn vocabulary/merges only on the training text."""

    from .tokenizer import TextTokenizer
    split = len(text) * 9 // 10
    tokenizer = TextTokenizer.train(text[:split], tokenizer_type, vocab_size)
    training = TokenDataset(tokenizer.encode(text[:split]), block_size)
    validation = TokenDataset(tokenizer.encode(text[split:]), block_size)
    if not len(training) or not len(validation):
        raise ValueError("Each text split needs at least block_size + 1 tokens")
    return tokenizer, training, validation


def token_passages(ids, block_size):
    """Partition next-token targets once, sharing one context token between passages."""
    return [ids[start:start + block_size + 1] for start in range(0, len(ids) - 1, block_size)]


def collate_passages(batch):
    inputs = pad_sequence([p[:-1] for p in batch], batch_first=True, padding_value=0)
    targets = pad_sequence([p[1:] for p in batch], batch_first=True, padding_value=-100)
    return inputs, targets
