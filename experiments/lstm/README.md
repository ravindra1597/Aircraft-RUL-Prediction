# LSTM

## Run provenance

Contribution by Garrett Rent (@grent1101-person), received in his final ZIP on December 15, 2026. The December 13 version of his experiment report stated: "The LSTM implementation was drafted with AI assistance (Claude) and reviewed by Garrett." This disclosure is retained from that earlier report.

One baseline run, seed 42 and split seed 42, CPU only (2 threads), PyTorch 2.15.0. This is **not** the same hardware or PyTorch version as the CNN and Transformer baselines (Colab Tesla T4, PyTorch 2.14.1), so rerun on Colab before adding it to `experiments/fd001_baseline/comparison.csv`.

Data: FD001 from the same [DemetraAS/C-MAPSS mirror](https://github.com/DemetraAS/C-MAPSS) (20,631 training rows, 13,096 test rows, 100 RUL labels). Shared `preprocessing.py` unchanged, giving 14,241 training, 3,490 validation and 100 test windows.

## Model

`models/lstm.py` → `LSTMRUL(in_features=14, seq_len=30)`:

- 2 stacked LSTM layers, hidden size 64, dropout 0.2 between layers
- hidden state after the last cycle → dropout 0.2 → `Linear(64, 1)`
- output multiplied by `output_scale=125.0`
- 53,825 trainable parameters

**Why `output_scale`:** LSTM hidden states are bounded to (−1, 1) by tanh. With raw-cycle targets and the shared recipe (Adam, lr 1e-3), an unscaled head climbs toward RUL ≈ 60–125 very slowly. In a 15-epoch validation-only check, validation RMSE was still 46.9 after 15 epochs without scaling and 13.5 with it. The scale is part of the model, so the shared preprocessing, loss and training recipe are unchanged.

## Configuration

Identical to the shared baseline: MSE loss, Adam (lr 0.001), batch 256, up to 100 epochs, early stopping patience 10, ReduceLROnPlateau factor 0.5 / patience 5, gradient clipping 1.0.

## Observed results

| Metric | LSTM (this run) | CNN (baseline) | Transformer (baseline) |
|---|---:|---:|---:|
| Validation RMSE (cycles) | 11.72 | 13.87 | 12.01 |
| Test RMSE (cycles) | 14.84 | 16.97 | 14.98 |
| Test MAE (cycles) | 10.92 | 12.84 | 11.77 |
| NASA score (sum) | 365.1 | 592.7 | 389.4 |
| Parameters | 53,825 | 24,993 | 67,969 |
| Best epoch / epochs run | 27 / 37 | 95 / 100 | 23 / 33 |

Single run, different hardware from the other two: treat the LSTM–Transformer gap (0.14 RMSE) as inconclusive until repeated over several seeds.

Test RMSE by actual RUL range (exploratory, not for model selection): 0–30: 3.07 (25 engines), 31–60: 11.61 (14), 61–90: 24.43 (15), 91–125: 12.33 (35), above 125: 22.62 (11). Like the other two models, errors are largest in the 61–90 range and above the 125 cap. 55 of 100 test predictions are overestimates; none are negative.

## Reproduce

```bash
python -m unittest discover -s tests -v
python -u train.py --model lstm --seed 42 --split-seed 42 --device cpu --threads 2 --evaluate-test
```

For a matched GPU comparison, use `--device cuda --threads 4` and the same Colab environment as the other baselines. Do not tune using the official test set.
