"""Train the Shakespeare GPT on next-token prediction."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, Subset

if not __package__:  # Also allow python src/training.py with package-relative model imports.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import prepare_datasets
from src.models.dispacther import MODEL_CLASSES, MODEL_DICTIONARY, MODEL_IDS, resolve_model_name
from src.models.ModernTransformer import ModernTransformer
from src.modern_training import evaluate_modern_transformer, train_modern_transformer



def split_dataset(dataset):
    """Hold out the final 10% of the text; discard windows crossing the split."""
    split = len(dataset.data) * 9 // 10
    train = Subset(dataset, range(split - dataset.block_size))
    validation = Subset(dataset, range(split, len(dataset)))
    if not len(train) or not len(validation):
        raise ValueError("Each text split needs at least block_size + 1 characters.")
    return train, validation


def batch_loss(model, x, y):
    if isinstance(model, ModernTransformer):
        return model(x, targets=y).loss  # Include weighted MoE/router objectives.
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(model, loader, device):
    if isinstance(model, ModernTransformer):
        return evaluate_modern_transformer(model, loader, device)  # CE only.
    model.eval()
    total_loss = 0.0
    tokens = 0
    for x, y in loader:
        count = (y != -100).sum().item()
        if count:
            loss = batch_loss(model, x.to(device), y.to(device))
            total_loss += loss.item() * count
            tokens += count
    if not tokens:
        raise ValueError("Validation loader must contain supervised tokens")
    return total_loss / tokens


def train(model, train_loader, val_loader, optimizer, device, eval_every, save_best, *, epochs=1):
    """Train for one optimizer step per batch and checkpoint by validation loss."""
    history = {"step": [], "train_loss": [], "val_loss": []}
    best_loss = float("inf")
    running_loss = 0.0
    batches = 0
    model.train()
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    total_steps = epochs * len(train_loader)
    step = 0
    for _ in range(epochs):
        for x, y in train_loader:
            step += 1
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, x.to(device), y.to(device))
            loss.backward()
            optimizer.step()

            running_loss += loss.detach().item()
            batches += 1
            if step % eval_every == 0 or step == total_steps:
                val_loss = evaluate(model, val_loader, device)
                train_loss = running_loss / batches
                history["step"].append(step)
                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)
                print(f"step {step}: train loss {train_loss:.4f}, "
                      f"validation loss {val_loss:.4f}", flush=True)
                if val_loss < best_loss:
                    best_loss = val_loss
                    save_best(step, val_loss)
                model.train()
                running_loss = 0.0
                batches = 0
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/input.txt")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer", choices=("char", "bpe"), default="char")
    parser.add_argument("--vocab-size", type=int, default=1024, help="Target BPE vocabulary size")
    parser.add_argument("--model", type=resolve_model_name, choices=MODEL_DICTIONARY,
                        default="Decoder Only", help="Registry name or legacy alias (custom/torch/transformer/modern)")
    parser.add_argument("--n-encoder-layers", type=int, default=1)
    parser.add_argument("--n-decoder-layers", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.block_size) < 1 or args.lr <= 0:
        parser.error("steps, batch-size, eval-every, block-size and lr must be positive")

    if args.n_encoder_layers < 1:
        parser.error("n-encoder-layers must be positive")
    if args.n_decoder_layers < 1:
        parser.error("n-decoder-layers must be positive")
    if args.checkpoint is None:
        args.checkpoint = Path(f"checkpoints/shakespeare_{MODEL_IDS[args.model]}_{args.tokenizer}.pt")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tokenizer, training, validation = prepare_datasets(
        args.data.read_text(encoding="utf-8"), args.block_size, args.tokenizer, args.vocab_size
    )
    sampler = RandomSampler(training, replacement=True, num_samples=args.steps * args.batch_size,
                            generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(training, batch_size=args.batch_size, sampler=sampler)

    # Evaluate the same windows across the held-out text at every checkpoint.
    count = min(256, len(validation))
    indices = [i * (len(validation) - 1) // max(1, count - 1) for i in range(count)]
    val_loader = DataLoader(Subset(validation, indices), batch_size=args.batch_size)

    model_args = dict(vocab_size=tokenizer.vocab_size, block_size=args.block_size,
                      d_model=args.d_model, n_heads=args.n_heads,
                      n_decoder_layers=args.n_decoder_layers)
    if args.model == "Transformer":
        model_args["n_encoder_layers"] = args.n_encoder_layers
    model = MODEL_DICTIONARY[args.model](**model_args).to(device)
    if args.model == "ModernTransformer":
        train_modern_transformer(model, train_loader, val_loader, device=device,
                                 lr=args.lr, eval_every=args.eval_every,
                                 checkpoint_path=args.checkpoint, tokenizer=tokenizer)
        return
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def save_best(step, val_loss):
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": MODEL_IDS[args.model], "model_state_dict": model.state_dict(), "model_args": model_args,
            "tokenizer": tokenizer.to_dict(),
            "step": step, "val_loss": val_loss,
        }, args.checkpoint)

    train(model, train_loader, val_loader, optimizer, device, args.eval_every, save_best)


if __name__ == "__main__":
    main()
