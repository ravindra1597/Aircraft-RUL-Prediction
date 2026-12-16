"""Synthetic CPU tests for shared training; no NASA data required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train import TrainConfig, build_model, main, run_epoch, train_model


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_config_validation(self):
        for kwargs in ({"epochs": 0}, {"lr": float("nan")}, {"val_engines": 100}, {"seed": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainConfig(**kwargs)

    def test_weighted_mse(self):
        x = torch.tensor([[1.], [2.], [3.]])
        y = torch.zeros(3)
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        model = nn.Flatten(start_dim=0, end_dim=1)
        self.assertAlmostEqual(run_epoch(model, loader, nn.MSELoss(), "cpu"), 14 / 3)

    def test_shape_mismatch(self):
        loader = DataLoader(TensorDataset(torch.zeros(2, 1), torch.zeros(2)))
        with self.assertRaises(ValueError):
            run_epoch(nn.Linear(1, 1), loader, nn.MSELoss(), "cpu")

    def test_early_stop_and_restore(self):
        model = nn.Linear(1, 1)
        config = TrainConfig(epochs=8, patience=2)
        calls = iter([1., 3., 1., 2., 1., 4., 1., 5.])
        def fake_epoch(model, loader, criterion, device, optimizer=None, clip=1.):
            if optimizer is not None:
                with torch.no_grad():
                    model.weight.add_(1.)
            return next(calls)
        initial = model.weight.detach().clone()
        with patch("train.run_epoch", side_effect=fake_epoch):
            metrics, history = train_model(model, None, None, config, "cpu")
        self.assertEqual(metrics["best_epoch"], 2)
        self.assertEqual(len(history), 4)
        torch.testing.assert_close(model.weight, initial + 2.)

    def test_cli_models_and_artifacts(self):
        rng = np.random.default_rng(3)
        arrays = tuple(a for n in (8, 4, 3) for a in (
            rng.normal(size=(n, 30, 14)).astype(np.float32), np.arange(n, dtype=np.float32)))
        with tempfile.TemporaryDirectory() as out, patch("train.load_fd001", return_value=arrays):
            for model in ("cnn", "transformer", "lstm"):
                with self.subTest(model=model):
                    args = ["--model", model, "--epochs", "2", "--batch-size", "4",
                            "--device", "cpu", "--threads", "1", "--output-dir", out]
                    run = main(args + ["--evaluate-test"])
                    self.assertEqual({p.name for p in run.iterdir()},
                                     {"config.json", "history.csv", "metrics.json", "best_model.pt", "predictions.csv"})
                    metrics = json.loads((run / "metrics.json").read_text())
                    self.assertIn("test_nasa_score", metrics)
                    ckpt = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
                    restored = build_model(model)
                    restored.load_state_dict(ckpt["model_state_dict"])
                    val_run = main(args)
                    self.assertNotEqual(val_run, run)
                    self.assertFalse((val_run / "predictions.csv").exists())
                    val_metrics = json.loads((val_run / "metrics.json").read_text())
                    self.assertNotIn("test_rmse", val_metrics)
                    self.assertEqual(val_metrics["val_rmse"], metrics["val_rmse"])


if __name__ == "__main__":
    unittest.main()
