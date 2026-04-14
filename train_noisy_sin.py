import argparse
import math
import random
import subprocess
from pathlib import Path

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


def summarize_tensor(name, tensor):
    flat = tensor.detach().reshape(-1).float()
    return {
        f"{name}/mean": flat.mean().item(),
        f"{name}/std": flat.std(unbiased=False).item(),
        f"{name}/min": flat.min().item(),
        f"{name}/max": flat.max().item(),
    }


def model_stats(model):
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    layer_count = sum(1 for module in model.modules() if isinstance(module, nn.Linear))
    return {
        "model/total_params": total_params,
        "model/trainable_params": trainable_params,
        "model/linear_layers": layer_count,
    }


def parameter_l2_norm(model):
    total = 0.0
    for param in model.parameters():
        total += param.detach().pow(2).sum().item()
    return total**0.5


def gradient_l2_norm(model):
    total = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total += param.grad.detach().pow(2).sum().item()
    return total**0.5


def max_gradient_abs(model):
    max_abs = 0.0
    for param in model.parameters():
        if param.grad is not None:
            max_abs = max(max_abs, param.grad.detach().abs().max().item())
    return max_abs


def resolve_device_info(device):
    if device.startswith("cuda") and torch.cuda.is_available():
        index = torch.cuda.current_device() if ":" not in device else int(device.split(":", 1)[1])
        props = torch.cuda.get_device_properties(index)
        return {
            "device/type": "cuda",
            "device/name": props.name,
            "device/total_memory_mb": round(props.total_memory / (1024**2), 2),
            "device/cuda_version": torch.version.cuda,
        }
    return {
        "device/type": "cpu",
        "device/name": "cpu",
    }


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


def get_git_status():
    try:
        result = subprocess.run(
            ["git", "status", "--short"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip() or None


def build_runtime_config(args):
    git_commit_hash = get_git_commit_hash()
    resolved_project = args.project or git_commit_hash or "learn-wandb-project1"
    git_status = get_git_status()

    config = vars(args).copy()
    config["project"] = resolved_project
    config["model"] = "mlp_regressor"
    config["target_function"] = "sin(x) + 0.35*sin(3x) + 0.1*cos(5x)"
    config["git_commit_hash"] = git_commit_hash
    config["git_dirty"] = bool(git_status)
    config["working_directory"] = str(Path.cwd())
    run = wandb.init(project=resolved_project, name=args.run_name, config=config)
    if git_status:
        run.summary["git/status"] = git_status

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
    wandb.config.update(
        {
            **model_stats(model),
            **resolve_device_info(runtime["device"]),
            **summarize_tensor("data/train_x", train_x),
            **summarize_tensor("data/train_y", train_y),
            **summarize_tensor("data/val_x", val_x),
            **summarize_tensor("data/val_y", val_y),
        },
        allow_val_change=True,
    )

    best_val_loss = float("inf")
    best_epoch = -1
    best_clean_mse = float("inf")
    best_snapshot = None

    for epoch in range(1, runtime["epochs"] + 1):
        model.train()
        running_loss = 0.0
        sample_count = 0
        epoch_grad_norm_sum = 0.0
        epoch_grad_max = 0.0
        update_count = 0

        for xb, yb in train_loader:
            xb = xb.to(runtime["device"])
            yb = yb.to(runtime["device"])

            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            grad_norm = gradient_l2_norm(model)
            grad_abs_max = max_gradient_abs(model)
            optimizer.step()

            batch_size = xb.size(0)
            running_loss += loss.item() * batch_size
            sample_count += batch_size
            epoch_grad_norm_sum += grad_norm
            epoch_grad_max = max(epoch_grad_max, grad_abs_max)
            update_count += 1

        train_loss = running_loss / sample_count
        val_loss = evaluate(model, loss_fn, val_loader, runtime["device"])
        model.eval()
        with torch.no_grad():
            val_preds = model(val_x.to(runtime["device"])).cpu()
            clean_mse = nn.functional.mse_loss(val_preds, val_clean_y).item()
            noisy_mse = nn.functional.mse_loss(val_preds, val_y).item()
            residuals = val_preds - val_clean_y

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_clean_mse = clean_mse
            best_snapshot = {
                "preds": val_preds.clone(),
                "residuals": residuals.clone(),
            }

        avg_grad_norm = epoch_grad_norm_sum / max(update_count, 1)
        param_norm = parameter_l2_norm(model)

        wandb.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/loss": val_loss,
                "best/val_loss": best_val_loss,
                "best/clean_mse": best_clean_mse,
                "val/clean_mse": clean_mse,
                "val/noisy_mse": noisy_mse,
                "train_vs_val/generalization_gap": val_loss - train_loss,
                "optim/lr": optimizer.param_groups[0]["lr"],
                "optim/avg_grad_norm": avg_grad_norm,
                "optim/max_grad_abs": epoch_grad_max,
                "model/param_norm": param_norm,
                "predictions/mean": val_preds.mean().item(),
                "predictions/std": val_preds.std(unbiased=False).item(),
                "residuals/mean": residuals.mean().item(),
                "residuals/std": residuals.std(unbiased=False).item(),
                "residuals/max_abs": residuals.abs().max().item(),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        if epoch == 1 or epoch % 50 == 0 or epoch == runtime["epochs"]:
            print(
                f"epoch={epoch:04d} train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f} clean_mse={clean_mse:.6f} "
                f"best_val_loss={best_val_loss:.6f} grad_norm={avg_grad_norm:.6f}"
            )

    model.eval()
    if best_snapshot is None:
        with torch.no_grad():
            val_preds = model(val_x.to(runtime["device"])).cpu()
        best_snapshot = {
            "preds": val_preds,
            "residuals": val_preds - val_clean_y,
        }

    wandb.summary["best_epoch"] = best_epoch
    wandb.summary["best_val_loss"] = best_val_loss
    wandb.summary["best_clean_mse"] = best_clean_mse
    wandb.summary["final_param_norm"] = parameter_l2_norm(model)

    artifact_table = wandb.Table(
        data=[
            [x.item(), noisy.item(), clean.item(), pred.item()]
            for x, noisy, clean, pred in zip(val_x, val_y, val_clean_y, best_snapshot["preds"])
        ],
        columns=["x", "noisy_target", "clean_target", "prediction"],
    )
    residual_table = wandb.Table(
        data=[
            [x.item(), residual.item(), abs(residual).item()]
            for x, residual in zip(val_x, best_snapshot["residuals"])
        ],
        columns=["x", "residual", "abs_residual"],
    )
    prediction_series = [
        [x.item(), noisy.item(), clean.item(), pred.item(), residual.item()]
        for x, noisy, clean, pred, residual in zip(
            val_x,
            val_y,
            val_clean_y,
            best_snapshot["preds"],
            best_snapshot["residuals"],
        )
    ]
    prediction_series.sort(key=lambda row: row[0])
    prediction_curve = wandb.Table(
        data=prediction_series,
        columns=["x", "noisy_target", "clean_target", "prediction", "residual"],
    )
    wandb.log(
        {
            "val/predictions": artifact_table,
            "val/residuals": residual_table,
            "charts/clean_target_curve": wandb.plot.line(
                prediction_curve,
                x="x",
                y="clean_target",
                title="Validation Clean Target",
            ),
            "charts/prediction_curve": wandb.plot.line(
                prediction_curve,
                x="x",
                y="prediction",
                title="Validation Predictions",
            ),
            "charts/noisy_target_curve": wandb.plot.line(
                prediction_curve,
                x="x",
                y="noisy_target",
                title="Validation Noisy Target",
            ),
            "charts/residual_curve": wandb.plot.line(
                prediction_curve,
                x="x",
                y="residual",
                title="Validation Residuals",
            ),
        }
    )
    wandb.finish()

    print(f"Training finished. best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f}")
    print(f"Best validation MSE against clean target: {best_clean_mse:.6f}")


def main():
    args = parse_args()
    _, runtime = build_runtime_config(args)
    train(runtime)


if __name__ == "__main__":
    main()
