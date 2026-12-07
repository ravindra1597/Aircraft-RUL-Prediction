# Transformer: preliminary FD001 experiment

## Run provenance

Recorded from Ravi's Google Colab console output (December 6, 2026 EST). One baseline run, not a multi-seed experiment. Model and training script at commit `ef6e8cb8aad9a0f308e251eba1d016db8bfbf29a`. GPU: Tesla T4; PyTorch 2.14.1+cu130 (as reported by Colab).

Data: [FD001 mirror](https://github.com/DemetraAS/C-MAPSS), row counts 20,631 training, 13,096 test, 100 test labels. These match the published FD001 dimensions; the files were not independently checksum-verified against NASA's original archive.

## Configuration

- Shared `preprocessing.py`: 80/20 engine split, seed 42, 14 sensors, 30-cycle windows, min-max scaling fitted on training engines only; capped training and validation RUL at 125, uncapped test targets; last window per test engine.
- Windows: 14,241 train; 3,490 validation; 100 test.
- Transformer: embedding 64, fixed sinusoidal positional encoding, 2 encoder layers, 4 attention heads, feedforward width 128, mean pooling, scalar linear output, dropout 0.2; 67,969 trainable parameters.
- MSE loss, Adam (learning rate 0.001), batch 256, maximum 100 epochs, early stopping patience 10, ReduceLROnPlateau factor 0.5 / patience 5, gradient clipping norm 1.0.

## Observed results

| Metric | Value |
|---|---:|
| Best validation RMSE (cycles) | 12.01 |
| Test RMSE (cycles) | 14.98 |
| Test MAE (cycles) | 11.77 |
| NASA asymmetric score (sum) | 389.4 |
| Best epoch | 23 |
| Early stopping epoch | 33 |
| Reported training duration (seconds) | 18.3 |

The learning rate was reduced after epoch 29; the best validation checkpoint was restored before evaluation. See [epoch history](transformer_fd001_history.csv) for the logged training MSE, validation RMSE, and post-scheduler learning rate. Values are transcribed at the precision printed by the script.

## Preliminary comparison

| Model | Validation RMSE | Test RMSE | NASA score |
|---|---:|---:|---:|
| CNN (Parth, PR #1) | 13.85 | 17.19 | 592.1 |
| Transformer (this run) | 12.01 | 14.98 | 389.4 |

Relative to the reported CNN run, Transformer test RMSE was 12.86% lower and NASA score was 34.23% lower. This is a single-run comparison using the common recipe; hardware differs and run-to-run variance is unknown. Validation uses capped targets across sliding windows, unlike the one-window uncapped official test. Avoid using test performance to choose hyperparameters. The CNN results are reported by Parth, not independently reproduced here.

## Reproduce

Place the three FD001 files in `data/` (see [dataset instructions](../../data/README.md)), install dependencies, and run from the repository root:

```bash
python -m pip install -r requirements.txt
python preprocessing.py
python -u scripts/transformer_quickrun.py
```

The results here are console-log records, not model artifacts. No trained checkpoint or per-engine predictions were supplied for this run. This benchmark uses simulated degradation data and is not a validated operational aircraft maintenance system.
