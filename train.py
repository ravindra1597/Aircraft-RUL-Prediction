"""Shared FD001 training pipeline; test evaluation is explicitly opt-in."""

import argparse
import csv
import json
import math
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from evaluate import evaluate_model
from preprocessing import load_fd001, get_dataloaders

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TrainConfig:
    model: str = "transformer"
    seed: int = 42
    split_seed: int = 42
    window: int = 30
    rul_cap: int = 125
    val_engines: int = 20
    batch_size: int = 256
    lr: float = 1e-3
    epochs: int = 100
    patience: int = 10
    scheduler_patience: int = 5
    lr_factor: float = 0.5
    clip: float = 1.0

    def __post_init__(self):
        if self.model not in ("cnn", "transformer", "lstm"):
            raise ValueError("Unknown model")
        if min(self.window, self.rul_cap, self.val_engines, self.batch_size,
               self.epochs, self.patience) < 1 or self.val_engines >= 100:
            raise ValueError("Positive sizes required; val_engines must be 1–99")
        if not (0 <= self.seed < 2**32 and 0 <= self.split_seed < 2**32):
            raise ValueError("Seeds must be unsigned 32-bit integers")
        if self.scheduler_patience < 0 or not all(math.isfinite(x) for x in
                (self.lr, self.lr_factor, self.clip)) or not (
                self.lr > 0 and self.clip > 0 and 0 < self.lr_factor < 1):
            raise ValueError("Invalid optimizer or scheduler settings")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(name, in_features=14, seq_len=30):
    if name == "cnn":
        from models.cnn import CNN1D
        cls = CNN1D
    elif name == "transformer":
        from models.transformer import TransformerRUL
        cls = TransformerRUL
    elif name == "lstm":
        from models import lstm
        cls = getattr(lstm, "LSTMRUL", None)
        if cls is None:
            raise NotImplementedError("LSTM pending: expected models.lstm.LSTMRUL")
    else:
        raise ValueError(f"Unknown model: {name}")
    return cls(in_features=in_features, seq_len=seq_len)


def run_epoch(model, loader, criterion, device, optimizer=None, clip=1.0):
    """Sample-weighted MSE; reject shape mismatches and nonfinite losses."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if training:
                optimizer.zero_grad()
            pred = model(xb)
            if yb.ndim != 1 or pred.shape != yb.shape or len(yb) != len(xb):
                raise ValueError("Model output and target must have shape (batch,)")
            loss = criterion(pred, yb)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError("Nonfinite loss")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                optimizer.step()
            total += value * len(xb)
            count += len(xb)
    if not count or not math.isfinite(total):
        raise ValueError("Empty loader or nonfinite epoch loss")
    return total / count


def train_model(model, train_loader, val_loader, config, device):
    """Fit on train only, select on validation MSE, restore best weights."""
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = ReduceLROnPlateau(optimizer, factor=config.lr_factor,
                                  patience=config.scheduler_patience)
    best_loss, best_epoch, best_state, wait = float("inf"), 0, None, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer, config.clip)
        val_loss = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        row = {"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss,
               "val_rmse": math.sqrt(val_loss), "lr_after_scheduler": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(f"Epoch {epoch:3d} | Train MSE {train_loss:.2f} | Val RMSE {row['val_rmse']:.2f} | LR {row['lr_after_scheduler']:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"best_epoch": best_epoch, "epochs_run": len(history),
            "val_rmse": math.sqrt(best_loss), "training_seconds": time.perf_counter() - start}, history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["cnn", "transformer", "lstm"])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--evaluate-test", action="store_true", help="Only for a fixed final configuration")
    for key, value in asdict(TrainConfig()).items():
        if key != "model":
            parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args(argv)
    try:
        config = TrainConfig(**{k: getattr(args, k) for k in asdict(TrainConfig())})
        if args.threads < 1:
            raise ValueError("threads must be positive")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
    except ValueError as exc:
        parser.error(str(exc))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    set_seed(config.seed)
    model = build_model(config.model, seq_len=config.window)
    arrays = load_fd001(str(args.data_dir), window=config.window, rul_cap=config.rul_cap,
                        val_engines=config.val_engines, seed=config.split_seed)
    train_dl, val_dl, test_dl = get_dataloaders(*arrays, batch_size=config.batch_size)
    print(f"Device: {device} | Model: {config.model}")
    metrics, history = train_model(model, train_dl, val_dl, config, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{config.model}_fd001_seed{config.seed}_", dir=args.output_dir))
    metadata = {**asdict(config), "dataset": "FD001", "data_dir": str(args.data_dir.resolve()),
                "device": str(device), "torch_version": str(torch.__version__), "threads": args.threads,
                "evaluate_test": args.evaluate_test, "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": asdict(config), "best_epoch": metrics["best_epoch"]}, run / "best_model.pt")
    (run / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (run / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    if args.evaluate_test:
        test_metrics, true, pred = evaluate_model(model, test_dl, device)
        metrics.update({f"test_{k}": v for k, v in test_metrics.items()})
        np.savetxt(run / "predictions.csv", np.column_stack((true, pred)), delimiter=",",
                   header="actual_rul,predicted_rul", comments="")
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Artifacts: {run}")
    return run


if __name__ == "__main__":
    main()
