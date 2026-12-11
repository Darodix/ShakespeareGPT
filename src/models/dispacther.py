"""Single model registry for notebooks, training and checkpoint loading.

Keep the historical filename ``dispacther.py`` for existing imports. Display
names are canonical; aliases let older CLI commands and checkpoints still load.
"""

from models.decoderonly import ShakeSpeareGPT_DecoderOnly
from models.transformer import Transformer

MODEL_DICTIONARY = {
    "Decoder Only": ShakeSpeareGPT_DecoderOnly,
    "Transformer": Transformer,
}

MODEL_ALIASES = {
    "custom": "Decoder Only",
    "transformer": "Transformer"
}

# Stable file-friendly names also preserve the existing CLI checkpoint paths.
MODEL_IDS = {name: alias for alias, name in MODEL_ALIASES.items()}


def resolve_model_name(name):
    """Return the dictionary key for a display name or historical identifier."""
    canonical = MODEL_ALIASES.get(name, name)
    if canonical not in MODEL_DICTIONARY:
        raise ValueError(f"Unknown model {name!r}; choose from {tuple(MODEL_DICTIONARY)}")
    return canonical


# Backward-compatible import for older notebooks/scripts; classes live above.
MODEL_CLASSES = {alias: MODEL_DICTIONARY[name] for alias, name in MODEL_ALIASES.items()}
