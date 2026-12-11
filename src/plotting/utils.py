"""Display training curves and validation perplexity for a saved run."""

from math import exp

import matplotlib.pyplot as plt


def plot_validation_loss(history, checkpoint, *, tokenizer_kind, save_path=None):
    """Plot the recorded cross-entropy and print the best validation perplexity."""
    if isinstance(history, list):
        steps = [record["step"] for record in history]
        train_losses = [record["train_lm_loss"] for record in history]
        val_losses = [record["val_loss"] for record in history]
    else:
        steps = history["step"]
        train_losses = history["train_loss"]
        val_losses = history["val_loss"]

    unit = "Character" if tokenizer_kind == "char" else "token"
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, train_losses, marker=".", label="Training loss")
    ax.plot(steps, val_losses, marker=".", linestyle="--", label="Validation loss")
    ax.scatter(
        checkpoint["step"], checkpoint["val_loss"],
        color="black", zorder=3, label="Best checkpoint",
    )
    ax.set(xlabel="Optimisation Step", ylabel=f"Cross-entropy for {unit}")
    ax.legend()
    fig.tight_layout()
    if save_path is None:
        plt.show()
    else:
        try:
            fig.savefig(save_path, dpi=150)
        finally:
            plt.close(fig)

    print(f"Perplexity of validation: {exp(checkpoint['val_loss']):.2f}")
