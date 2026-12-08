"""Architecture-independent RUL metrics, inference and plots."""

import numpy as np
import torch


def _errors(y_true, y_pred):
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if true.ndim != 1 or pred.shape != true.shape or true.size == 0:
        raise ValueError("Expected nonempty, matching 1-D target and prediction arrays")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("Targets and predictions must be finite")
    with np.errstate(over="raise", invalid="raise"):
        return pred - true


def calculate_rmse(y_true, y_pred):
    """Root mean squared error in cycles."""
    with np.errstate(over="raise", invalid="raise"):
        return float(np.sqrt(np.mean(_errors(y_true, y_pred) ** 2)))


def calculate_mae(y_true, y_pred):
    """Mean absolute error in cycles."""
    with np.errstate(over="raise", invalid="raise"):
        return float(np.mean(np.abs(_errors(y_true, y_pred))))


def calculate_nasa_score(y_true, y_pred):
    """Sum asymmetric FD001 penalties; overestimates are penalized more."""
    error = _errors(y_true, y_pred)
    with np.errstate(over="raise", invalid="raise"):
        return float(np.expm1(np.where(error < 0, -error / 13, error / 10)).sum())


def calculate_metrics(y_true, y_pred):
    """Return unrounded, JSON-compatible metrics. No clipping is applied."""
    return {"rmse": calculate_rmse(y_true, y_pred),
            "mae": calculate_mae(y_true, y_pred),
            "nasa_score": calculate_nasa_score(y_true, y_pred)}


def predict(model, loader, device=None):
    """Return (y_true, y_pred) in loader order; model must already be on device.

    Uses evaluation mode and restores the original training flags afterwards.
    Both model output and target must have shape (batch,).
    """
    if device is None:
        first = next(model.parameters(), None)
        if first is None:
            first = next(model.buffers(), None)
        device = first.device if first is not None else torch.device("cpu")
    flags = [(module, module.training) for module in model.modules()]
    targets, predictions = [], []
    try:
        model.eval()
        with torch.no_grad():
            for xb, yb in loader:
                pred = model(xb.to(device))
                if yb.ndim != 1 or pred.shape != yb.shape or len(yb) != len(xb):
                    raise ValueError("Model output and target must both have shape (batch,)")
                targets.append(yb.detach().cpu().to(torch.float64).numpy())
                predictions.append(pred.detach().cpu().to(torch.float64).numpy())
    finally:
        for module, flag in flags:
            module.training = flag
    if not targets:
        raise ValueError("Cannot evaluate an empty loader")
    true, pred = np.concatenate(targets), np.concatenate(predictions)
    _errors(true, pred)
    return true, pred


def evaluate_model(model, loader, device=None):
    """Return (metrics, y_true, y_pred) from a single inference pass."""
    true, pred = predict(model, loader, device)
    return calculate_metrics(true, pred), true, pred


def plot_predictions(y_true, y_pred, ax=None):
    """Plot actual vs predicted cycles and the ideal diagonal; return Axes."""
    import matplotlib.pyplot as plt
    _errors(y_true, y_pred)
    true, pred = np.asarray(y_true), np.asarray(y_pred)
    if ax is None:
        _, ax = plt.subplots()
    low, high = min(true.min(), pred.min()), max(true.max(), pred.max())
    ax.scatter(true, pred, alpha=0.7, label="Predictions")
    ax.plot([low, high], [low, high], "--", label="Ideal")
    ax.set(xlabel="Actual RUL (cycles)", ylabel="Predicted RUL (cycles)",
           title="Actual vs predicted RUL")
    ax.legend()
    return ax


def plot_training_history(history, ax=None):
    """Plot train/validation RMSE from epoch, train_mse, val_rmse records."""
    import matplotlib.pyplot as plt
    rows = list(history)
    if not rows:
        raise ValueError("History must contain at least one epoch")
    epochs = [row["epoch"] for row in rows]
    train = np.asarray([row["train_mse"] for row in rows], dtype=float)
    val = np.asarray([row["val_rmse"] for row in rows], dtype=float)
    if not np.isfinite(train).all() or not np.isfinite(val).all() or (train < 0).any() or (val < 0).any():
        raise ValueError("History losses must be finite and nonnegative")
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(epochs, np.sqrt(train), label="Train RMSE")
    ax.plot(epochs, val, label="Validation RMSE")
    ax.set(xlabel="Epoch", ylabel="RMSE (cycles)", title="Training history")
    ax.legend()
    return ax
