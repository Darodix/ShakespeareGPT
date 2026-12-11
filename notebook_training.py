"""Helper code to train a notebook model and verify the best checkpoint from that run."""

import csv
import json
from math import isclose
from uuid import uuid4
import torch
from src.checkpoints import load_model_checkpoint
from src.models.dispacther import MODEL_DICTIONARY, MODEL_IDS, resolve_model_name
from src.plotting.utils import plot_validation_loss
from src.training import evaluate, train


def train_notebook_run(
    model_type, model_args, tokenizer, train_loader, val_loader, *,
    device, checkpoint_dir, learning_rate, epochs, eval_every,
    activation, n_encoder_layers, training_mode=None,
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

    stem = checkpoint_path.stem
    history_path = checkpoint_dir / "loss_history" / f"{stem}.csv"
    plot_path = checkpoint_dir / "loss_plots" / f"{stem}.png"
    manifest_path = checkpoint_dir / f"{stem}.json"
    history_path.parent.mkdir(exist_ok=True)
    plot_path.parent.mkdir(exist_ok=True)
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "train_loss", "val_loss"))
        writer.writerows(zip(history["step"], history["train_loss"], history["val_loss"], strict=True))
    plot_validation_loss(history, checkpoint, tokenizer_kind=tokenizer.kind, save_path=plot_path)
    manifest = {
        "run_id": run_id, "model_name": model_name, "model_args": model_args,
        "tokenizer": tokenizer.kind,
        "training": {
            "loss_function": "torch.nn.functional.cross_entropy",
            "mode": training_mode, "optimizer": "Adam", "learning_rate": learning_rate,
            "batch_size": train_loader.batch_size, "epochs": epochs, "steps": history["step"][-1],
            "eval_every": eval_every, "validation_windows": len(val_loader.dataset), "seed": 42,
        },
        "best_step": checkpoint["step"], "best_val_loss": checkpoint["val_loss"],
        "artifacts": {
            "checkpoint": checkpoint_path.name,
            "loss_history": history_path.relative_to(checkpoint_dir).as_posix(),
            "loss_plot": plot_path.relative_to(checkpoint_dir).as_posix(),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    run.update(history_path=history_path, plot_path=plot_path, manifest_path=manifest_path)
    print(f"Saved run manifest: {manifest_path}")
    print(f"Loaded best step {checkpoint['step']} from run {run_id}; validation CE {restored_loss:.4f}")
    return run, best_model, saved_tokenizer, checkpoint, history, restored_loss
