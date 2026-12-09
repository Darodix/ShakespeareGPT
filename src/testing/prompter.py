"""Inspect next-token probabilities and sample saved Shakespeare models."""

from math import isfinite

import torch

from models.dispacther import resolve_model_name


@torch.inference_mode()
def next_token_probs(model, model_name, token_ids, *, temperature=1.0, top_k=None):
    """Return the next-token distribution for a single prompt."""
    if not isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")

    if model_name == "ModernTransformer":
        if token_ids.size(1) > model.block_size:
            raise ValueError("Prompt exceeds ModernTransformer's context limit.")
        context = token_ids
    else:
        context = token_ids[:, -model.block_size:]

    logits = model(context)[0, -1].float()
    if temperature == 0:
        return torch.zeros_like(logits).scatter_(0, logits.argmax().reshape(1), 1.0)

    # Center first to avoid positive overflow for very small temperatures.
    logits = (logits - logits.max()) / temperature
    if top_k is not None:
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer or None")
        values, indices = logits.topk(min(top_k, logits.numel()))
        logits = torch.full_like(logits, float("-inf")).scatter_(0, indices, values)

    return logits.softmax(dim=-1)


def inspect_prompt(model, model_name, tokenizer, prompt, device, *, temperature=1.0, top_k=None):
    """Print the five most likely next tokens for the requested sampling settings."""
    if not prompt:
        raise ValueError("Enter a nonempty prompt.")
    model_name = resolve_model_name(model_name)
    token_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    model.eval()
    probabilities = next_token_probs(
        model, model_name, token_ids, temperature=temperature, top_k=top_k,
    )
    top_probs, top_ids = probabilities.topk(min(5, tokenizer.vocab_size))
    print(f"Next token after {prompt!r} | temperature {temperature:g}")
    for index, probability in zip(top_ids.tolist(), top_probs.tolist()):
        print(f"{tokenizer.token_label(index)!r:>12}  {probability:6.1%}")


@torch.inference_mode()
def generate_continuation(
    model, model_name, tokenizer, prompt, device, *,
    new_tokens, seed, temperature=1.0, top_k=None, use_cache=True,
):
    """Return the prompt and its continuation, capped at the ModernTransformer limit."""
    if not prompt:
        raise ValueError("Enter a nonempty prompt.")
    model_name = resolve_model_name(model_name)
    device = torch.device(device)
    tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    model.eval()
    if model_name == "ModernTransformer":
        remaining = model.block_size - tokens.size(1)
        if remaining < 0:
            raise ValueError("Prompt exceeds the configured context length.")
        if use_cache and remaining < new_tokens:
            print(f"Context limit: generating {remaining} new tokens.")
        new_tokens = min(new_tokens, remaining)
        if use_cache:
            cuda_devices = [device] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(seed)
                tokens = model.generate(
                    tokens, max_new_tokens=new_tokens, temperature=temperature, top_k=top_k,
                )
            return tokenizer.decode(tokens[0].tolist())

    rng = torch.Generator(device=device).manual_seed(seed)
    for _ in range(new_tokens):
        probabilities = next_token_probs(
            model, model_name, tokens, temperature=temperature, top_k=top_k,
        )
        if temperature == 0:
            next_id = probabilities.argmax()
        else:
            next_id = torch.multinomial(probabilities, 1, generator=rng)
        tokens = torch.cat((tokens, next_id.reshape(1, 1)), dim=1)
    return tokenizer.decode(tokens[0].tolist())
