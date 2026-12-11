"""Reload model/tokenizer pairs through the shared registry with run checks."""

import torch

from .models.dispacther import MODEL_DICTIONARY, resolve_model_name
from .tokenizer import TextTokenizer


def load_model_checkpoint(path, device="cpu", *, expected_run_id=None,
                          expected_model_name=None, expected_model_args=None,
                          expected_tokenizer=None):
    """Load a checkpoint, optionally enforcing the completed run's identity.

    Legacy model identifiers are accepted. Notebook callers pass all expected
    fields to reject stale checkpoints before constructing an inference model.
    Returns (eval-mode model, saved tokenizer, checkpoint metadata).
    """
    saved = torch.load(path, map_location=device, weights_only=True)
    name = resolve_model_name(saved["model_type"])
    if expected_run_id is not None and saved.get("run_id") != expected_run_id:
        raise ValueError("Checkpoint belongs to a different training run")
    if expected_model_name is not None and name != resolve_model_name(expected_model_name):
        raise ValueError("Checkpoint model does not match the completed training run")
    if expected_model_args is not None and saved["model_args"] != expected_model_args:
        raise ValueError("Checkpoint architecture does not match the completed training run")
    if expected_tokenizer is not None and saved["tokenizer"] != expected_tokenizer:
        raise ValueError("Checkpoint tokenizer does not match the training/validation data")
    model = MODEL_DICTIONARY[name](**saved["model_args"]).to(device)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    tokenizer = TextTokenizer.from_dict(saved["tokenizer"])
    return model, tokenizer, saved
