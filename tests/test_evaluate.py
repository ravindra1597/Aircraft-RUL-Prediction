"""Unit tests for the shared evaluation interface; no dataset required."""

import math
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate import (calculate_metrics, calculate_nasa_score, evaluate_model,
                      predict, plot_predictions, plot_training_history)


class Echo(nn.Module):
    def forward(self, x):
        return x[:, 0, 0]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        x = torch.tensor([60., 100., 80.]).reshape(3, 1, 1)
        y = torch.full((3,), 80.)
        self.loader = DataLoader(TensorDataset(x, y), batch_size=2)

    def test_manual_metrics(self):
        m = calculate_metrics([80, 80, 80], [60, 100, 80])
        self.assertAlmostEqual(m["rmse"], math.sqrt(800 / 3))
        self.assertAlmostEqual(m["mae"], 40 / 3)
        self.assertAlmostEqual(m["nasa_score"], math.expm1(20 / 13) + math.expm1(2))

    def test_perfect_predictions(self):
        self.assertEqual(calculate_metrics([1, 2], [1, 2]),
                         {"rmse": 0., "mae": 0., "nasa_score": 0.})

    def test_asymmetry_and_sum(self):
        early = calculate_nasa_score([80], [60])
        late = calculate_nasa_score([80], [100])
        self.assertGreater(late, early)
        self.assertAlmostEqual(calculate_nasa_score([80, 80], [100, 100]), 2 * late)

    def test_no_clipping(self):
        self.assertEqual(calculate_metrics([145, 5], [150, -5])["mae"], 7.5)

    def test_invalid_arrays(self):
        for true, pred in [([], []), ([1, 2], [1]), ([1], [[1]]),
                           ([float("nan")], [1]), ([1], [float("inf")])]:
            with self.subTest(true=true, pred=pred), self.assertRaises(ValueError):
                calculate_metrics(true, pred)

    def test_inference_order_and_mode(self):
        model = Echo().train()
        metrics, true, pred = evaluate_model(model, self.loader)
        np.testing.assert_array_equal(true, [80, 80, 80])
        np.testing.assert_array_equal(pred, [60, 100, 80])
        self.assertEqual(metrics, calculate_metrics(true, pred))
        self.assertTrue(model.training)
        model.eval()
        predict(model, self.loader)
        self.assertFalse(model.training)

    def test_shape_mismatch(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(1, 1)).train()
        with self.assertRaises(ValueError):
            predict(model, self.loader)
        self.assertTrue(model.training)

    def test_empty_loader(self):
        loader = DataLoader(TensorDataset(torch.empty(0, 1, 1), torch.empty(0)))
        with self.assertRaises(ValueError):
            predict(Echo(), loader)

    def test_plots(self):
        ax = plot_predictions([80, 80], [60, 100])
        self.assertEqual(len(ax.collections), 1)
        ax = plot_training_history([{"epoch": 1, "train_mse": 9, "val_rmse": 2}])
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [3])
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
