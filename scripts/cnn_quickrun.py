"""Train and evaluate the 1D CNN on FD001.

Recipe: MSE loss, Adam lr=1e-3, ReduceLROnPlateau (factor 0.5),
batch 256, up to 100 epochs, early stopping patience 10, grad clip 1.0.
"""

import sys, os, time, random
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from preprocessing import load_fd001, get_dataloaders
from models.cnn import CNN1D

# ---- reproducibility ----
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

# ---- hyperparameters ----
BATCH = 256
LR = 1e-3
EPOCHS = 100
PATIENCE = 10
CLIP = 1.0

# ---- device ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ---- data ----
X_tr, y_tr, X_va, y_va, X_te, y_te = load_fd001()
train_dl, val_dl, test_dl = get_dataloaders(X_tr, y_tr, X_va, y_va, X_te, y_te,
                                            batch_size=BATCH)
print(f"Train {len(X_tr)} | Val {len(X_va)} | Test {len(X_te)}")

# ---- model ----
model = CNN1D().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=5)

total_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {total_params:,}")


def run_epoch(loader, train=True):
    model.train(train)
    total_loss, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                optimizer.step()
            total_loss += loss.item() * len(xb)
            n += len(xb)
    return total_loss / n


def evaluate_test():
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in test_dl:
            preds.append(model(xb.to(device)).cpu())
    pred = torch.cat(preds).numpy()
    true = y_te

    rmse = np.sqrt(np.mean((pred - true) ** 2))

    d = pred - true
    scores = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    nasa_score = scores.sum()
    return rmse, nasa_score, pred


# ---- training loop ----
best_val = float("inf")
best_epoch = 0
wait = 0
best_state = None

header = f"{'Ep':>3}  {'Train':>10}  {'Val':>10}  {'LR':>10}"
print(header)
print("-" * len(header))

t0 = time.time()

for epoch in range(1, EPOCHS + 1):
    train_loss = run_epoch(train_dl, train=True)
    val_loss = run_epoch(val_dl, train=False)
    scheduler.step(val_loss)
    lr_now = optimizer.param_groups[0]["lr"]

    if epoch <= 10 or epoch % 5 == 0 or val_loss < best_val:
        print(f"{epoch:3d}  {train_loss:10.2f}  {val_loss:10.2f}  {lr_now:10.6f}")

    if val_loss < best_val:
        best_val = val_loss
        best_epoch = epoch
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        wait = 0
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"Early stop at epoch {epoch} (best was {best_epoch})")
            break

elapsed = time.time() - t0
print(f"\nTraining time: {elapsed:.1f}s")

# ---- reload best and evaluate ----
model.load_state_dict(best_state)
model.to(device)

val_rmse = np.sqrt(best_val)
test_rmse, nasa_score, test_pred = evaluate_test()

print(f"\nBest epoch: {best_epoch}")
print(f"Val  RMSE: {val_rmse:.2f} cycles")
print(f"Test RMSE: {test_rmse:.2f} cycles")
print(f"NASA score: {nasa_score:.1f}")
print(f"Parameters: {total_params:,}")
