"""Helper code to train a notebook model and verify the best checkpoint from that run."""

from math import isclose
from uuid import uuid4
import torch
from src.checkpoints import load_model_checkpoint
from src.models.dispacther import MODEL_DICTIONARY, MODEL_IDS, resolve_model_name
from src.training import evaluate, train


def train_notebook_run(
    model_type, model_args, tokenizer, train_loader, val_loader, *,
    device, checkpoint_dir, learning_rate, epochs, eval_every,
    activation, n_encoder_layers,
):
    """Return run metadata, the reloaded model and tokenizer, checkpoint, history, and verified loss."""
    model_name = resolve_model_name(model_type)
    model_args = model_args.copy()
    model_args["activation"] = activation
    if model_name == "Transformer":
        model_args["n_encoder_layers"] = n_encoder_layers

    torch.manual_seed(42)
    # Reset the sampler too so training-cell reruns begin with the same batches.
    train_loader.sampler.generator.manual_seed(42)
    model = MODEL_DICTIONARY[model_name](**model_args).to(device)
    run_id = uuid4().hex
    checkpoint_path = checkpoint_dir / f"{MODEL_IDS[model_name]}_{tokenizer.kind}_{run_id}.pt"
    tokenizer_state = tokenizer.to_dict()
    run = dict(
        run_id=run_id, model_name=model_name, model_args=model_args,
        tokenizer=tokenizer_state, checkpoint_path=checkpoint_path,
    )
    print(f"{model_name}: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Run {run_id} | checkpoint: {checkpoint_path}")

    def save_best(step, val_loss):
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": model_name, "model_args": model_args,
            "model_state_dict": model.state_dict(), "tokenizer": tokenizer_state,
            "run_id": run_id, "step": step, "val_loss": val_loss,
        }, checkpoint_path)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = train(
        model, train_loader, val_loader, optimizer, device, eval_every, save_best,
        epochs=epochs)

    best_model, saved_tokenizer, checkpoint = load_model_checkpoint(
        checkpoint_path, device=device, expected_run_id=run_id,
        expected_model_name=model_name, expected_model_args=model_args,
        expected_tokenizer=tokenizer_state,
    )


    restored_loss = evaluate(best_model, val_loader, device)

    if not isclose(restored_loss, checkpoint["val_loss"], rel_tol=1e-5, abs_tol=1e-6):
        raise RuntimeError("Restored validation loss does not match this run's saved score.")

    print(f"Loaded best step {checkpoint['step']} from run {run_id}; validation CE {restored_loss:.4f}")
    return run, best_model, saved_tokenizer, checkpoint, history, restored_loss
