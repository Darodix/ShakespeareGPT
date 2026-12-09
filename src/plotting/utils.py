"""Display training curves and validation perplexity for a saved run."""

from math import exp

import matplotlib.pyplot as plt


def plot_validation_loss(history, checkpoint, *, tokenizer_kind):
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
    _, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, train_losses, label="Training loss")
    ax.plot(steps, val_losses, label="Validation loss")
    ax.scatter(
        checkpoint["step"], checkpoint["val_loss"],
        color="black", zorder=3, label="Best checkpoint",
    )
    ax.set(xlabel="Optimisation Step", ylabel=f"Cross-entropy for {unit}")
    ax.legend()
    plt.show()

    print(f"Perplexity of validation: {exp(checkpoint['val_loss']):.2f}")
