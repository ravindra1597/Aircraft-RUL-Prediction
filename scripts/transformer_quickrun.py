"""Train the FD001 Transformer using the shared CNN baseline recipe."""

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing import load_fd001, get_dataloaders
from models.transformer import TransformerRUL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays = load_fd001(str(args.data_dir))
    train_dl, val_dl, test_dl = get_dataloaders(*arrays, batch_size=256)
    model = TransformerRUL().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    print(f"Device: {device} | Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train {len(arrays[0])} | Val {len(arrays[2])} | Test {len(arrays[4])}")

    def run_epoch(loader, training):
        model.train(training)
        total, n = 0.0, 0
        with torch.set_grad_enabled(training):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                if training:
                    optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                if training:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                total += loss.item() * len(xb)
                n += len(xb)
        return total / n

    best_loss, best_epoch, best_state, wait = float("inf"), 0, None, 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(train_dl, True)
        val_loss = run_epoch(val_dl, False)
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise RuntimeError("Non-finite training or validation loss")
        scheduler.step(val_loss)
        print(f"Epoch {epoch:3d} | Train MSE {train_loss:9.2f} | Val RMSE {np.sqrt(val_loss):7.2f} | LR {optimizer.param_groups[0]['lr']:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                print(f"Early stop at epoch {epoch}")
                break
    model.load_state_dict(best_state)
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            predictions.append(model(xb.to(device)).cpu().numpy())
            targets.append(yb.numpy())
    errors = np.concatenate(predictions).astype(np.float64) - np.concatenate(targets)
    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(np.abs(errors))
    score = np.expm1(np.where(errors < 0, -errors / 13, errors / 10)).sum()
    print(f"Best epoch: {best_epoch}")
    print(f"Val RMSE: {np.sqrt(best_loss):.2f} cycles")
    print(f"Test RMSE: {rmse:.2f} cycles")
    print(f"Test MAE: {mae:.2f} cycles")
    print(f"NASA score: {score:.1f}")
    print(f"Elapsed: {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
