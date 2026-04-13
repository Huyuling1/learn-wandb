import argparse
import math
import random
import subprocess

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import wandb


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a small neural network to fit a noisy sine curve."
    )
    parser.add_argument("--project", default=None)
    parser.add_argument("--run-name", "--run_name", dest="run_name", default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=64)
    parser.add_argument("--hidden-dim", "--hidden_dim", dest="hidden_dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=1e-4
    )
    parser.add_argument("--noise-std", "--noise_std", dest="noise_std", type=float, default=0.15)
    parser.add_argument("--train-size", "--train_size", dest="train_size", type=int, default=512)
    parser.add_argument("--val-size", "--val_size", dest="val_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataset(num_samples, noise_std):
    x = torch.linspace(-2 * math.pi, 2 * math.pi, steps=num_samples).unsqueeze(1)
    clean_y = torch.sin(x) + 0.35 * torch.sin(3 * x) + 0.1 * torch.cos(5 * x)
    noisy_y = clean_y + torch.randn_like(clean_y) * noise_std
    return x, noisy_y, clean_y


def build_model(hidden_dim, layers):
    modules = [nn.Linear(1, hidden_dim), nn.Tanh()]
    for _ in range(max(0, layers - 1)):
        modules.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
    modules.append(nn.Linear(hidden_dim, 1))
    return nn.Sequential(*modules)


def evaluate(model, loss_fn, loader, device):
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = model(xb)
            loss = loss_fn(preds, yb)
            batch_size = xb.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size
    return total_loss / total_count


def get_git_commit_hash():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip() or None


def build_runtime_config(args):
    git_commit_hash = get_git_commit_hash()
    resolved_project = args.project or git_commit_hash

    config = vars(args).copy()
    config["project"] = resolved_project
    config["model"] = "mlp_regressor"
    config["target_function"] = "sin(x) + 0.35*sin(3x) + 0.1*cos(5x)"
    config["git_commit_hash"] = git_commit_hash
    run = wandb.init(project=resolved_project, name=args.run_name, config=config)

    runtime = dict(run.config)
    runtime["device"] = args.device
    runtime["project"] = resolved_project
    runtime["run_name"] = args.run_name
    return run, runtime


def train(runtime):
    set_seed(runtime["seed"])

    train_x, train_y, _ = build_dataset(runtime["train_size"], runtime["noise_std"])
    val_x, val_y, val_clean_y = build_dataset(runtime["val_size"], runtime["noise_std"])

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=runtime["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=runtime["batch_size"],
        shuffle=False,
    )

    model = build_model(runtime["hidden_dim"], runtime["layers"]).to(runtime["device"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=runtime["lr"],
        weight_decay=runtime["weight_decay"],
    )
    loss_fn = nn.MSELoss()
    wandb.watch(model, log="gradients", log_freq=50)

    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(1, runtime["epochs"] + 1):
        model.train()
        running_loss = 0.0
        sample_count = 0

        for xb, yb in train_loader:
            xb = xb.to(runtime["device"])
            yb = yb.to(runtime["device"])

            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()

            batch_size = xb.size(0)
            running_loss += loss.item() * batch_size
            sample_count += batch_size

        train_loss = running_loss / sample_count
        val_loss = evaluate(model, loss_fn, val_loader, runtime["device"])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

        wandb.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/loss": val_loss,
                "best/val_loss": best_val_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        if epoch == 1 or epoch % 50 == 0 or epoch == runtime["epochs"]:
            print(
                f"epoch={epoch:04d} train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f} best_val_loss={best_val_loss:.6f}"
            )

    model.eval()
    with torch.no_grad():
        val_preds = model(val_x.to(runtime["device"])).cpu()
        clean_mse = nn.functional.mse_loss(val_preds, val_clean_y).item()

    wandb.summary["best_epoch"] = best_epoch
    wandb.summary["best_val_loss"] = best_val_loss
    wandb.summary["val_clean_mse"] = clean_mse

    artifact_table = wandb.Table(
        data=[
            [x.item(), noisy.item(), clean.item(), pred.item()]
            for x, noisy, clean, pred in zip(val_x, val_y, val_clean_y, val_preds)
        ],
        columns=["x", "noisy_target", "clean_target", "prediction"],
    )
    wandb.log({"val/predictions": artifact_table})
    wandb.finish()

    print(f"Training finished. best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f}")
    print(f"Validation MSE against clean sin(x): {clean_mse:.6f}")


def main():
    args = parse_args()
    _, runtime = build_runtime_config(args)
    train(runtime)


if __name__ == "__main__":
    main()
