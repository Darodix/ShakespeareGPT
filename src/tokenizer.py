"""Character and byte-level BPE tokenizers with checkpoint-safe serialization."""


class TextTokenizer:
    def __init__(self, kind, chars=None, backend=None):
        self.kind = kind
        self.chars = chars
        self.backend = backend
        self.stoi = {ch: i for i, ch in enumerate(chars)} if chars is not None else None

    @classmethod
    def train(cls, text, kind="char", vocab_size=1024):
        if not text:
            raise ValueError("Tokenizer training text must not be empty")
        if kind == "char":
            return cls(kind, chars=sorted(set(text)))
        if kind != "bpe":
            raise ValueError("tokenizer must be 'char' or 'bpe'")
        if vocab_size < 256:
            raise ValueError("Byte-level BPE needs vocab_size >= 256")
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        backend = Tokenizer(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, min_frequency=2, show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        backend.train_from_iterator(text.splitlines(keepends=True), trainer=trainer)
        return cls(kind, backend=backend)

    @property
    def vocab_size(self):
        return len(self.chars) if self.kind == "char" else self.backend.get_vocab_size()

    def encode(self, text):
        if self.kind == "bpe":
            return self.backend.encode(text).ids
        unknown = set(text) - self.stoi.keys()
        if unknown:
            raise ValueError(f"Characters outside training vocabulary: {sorted(unknown)!r}; use BPE for arbitrary text")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        if self.kind == "bpe":
            return self.backend.decode(list(ids))
        return "".join(self.chars[i] for i in ids)

    def token_label(self, token_id):
        """Show BPE's byte representation rather than decoding partial UTF-8 bytes."""
        return self.chars[token_id] if self.kind == "char" else self.backend.id_to_token(token_id)

    def to_dict(self):
        if self.kind == "char":
            return {"kind": "char", "chars": self.chars}
        return {"kind": "bpe", "json": self.backend.to_str()}

    @classmethod
    def from_dict(cls, state):
        if state["kind"] == "char":
            return cls("char", chars=state["chars"])
        if state["kind"] != "bpe":
            raise ValueError("Unknown tokenizer kind in checkpoint")
        from tokenizers import Tokenizer
        return cls("bpe", backend=Tokenizer.from_str(state["json"]))
