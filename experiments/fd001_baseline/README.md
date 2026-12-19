# FD001 shared-pipeline baseline: integration test report

## Provenance and protocol

Experiments run in Google Colab on December 9, 2026, using source commit `c5f9f1ae635c7eb0f638218fcb837f9b67a04513`, Tesla T4 GPU and PyTorch 2.14.1+cu130. Training and split seeds both 42. These are fixed baseline reproduction experiments, not a hyperparameter search or an independent statistical comparison.

Dataset: FD001 from the [DemetraAS/C-MAPSS mirror](https://github.com/DemetraAS/C-MAPSS). Colab verified 20,631 training rows, 13,096 test rows and 100 RUL labels. Shared preprocessing unchanged: 14 sensors, 30 cycles per window, engine-disjoint 80/20 training/validation split, training-only min-max scaling, RUL capped at 125 for training/validation and uncapped for test. Test uses the final window per engine. The original dataset bytes, exact split IDs and scaler statistics were not included in this export; no equivalence to NASA's original archive has been established.

## Reproduce

From the experiment source commit, install requirements, place FD001 files in data/, and run:

```bash
python -m unittest discover -s tests -v
python -u train.py --model cnn --seed 42 --split-seed 42 --device cuda --evaluate-test
python -u train.py --model transformer --seed 42 --split-seed 42 --device cuda --evaluate-test
```

For tuning, omit --evaluate-test and select using validation data only. Repeated experiments may differ across environments. Both runs used Adam, MSE, batch 256, initial LR 0.001, up to 100 epochs, scheduler patience 5/factor 0.5, early stopping patience 10 and gradient clipping 1.0. The two exported configurations differ only in architecture and parameter count.

## Results

| Metric | CNN | Transformer |
|---|---:|---:|
| Validation RMSE (cycles) | 13.8703 | 12.0121 |
| Test RMSE (cycles) | 16.9698 | 14.9751 |
| Test MAE (cycles) | 12.8402 | 11.7729 |
| NASA score (sum) | 592.6649 | 389.3714 |
| Parameters | 24,993 | 67,969 |
| Best epoch | 95 | 23 |
| Epochs run | 100 | 33 |
| Training seconds | 35.9388 | 19.8885 |

Transformer validation RMSE, test RMSE, test MAE and NASA score were lower by approximately 13.40%, 11.75%, 8.31% and 34.30%, respectively. It used more parameters and approximately 0.60 seconds/epoch versus CNN's 0.36 seconds/epoch. Shorter total training duration reflects fewer epochs, not necessarily lower per-inference cost.

CNN performance is close to Parth's original CPU run (test RMSE 17.19, NASA score 592.1); Transformer matches the historical quickrun values to their reported precision, including the 33 logged epochs. The [original Transformer record](../transformer/README.md) is retained. LSTM is not included.

## Integration and artifact verification

- User-reported Colab console: all 14 unit tests passed in 6.881 seconds (synthetic CPU tests).
- Actual FD001 GPU training completed for both CNN and Transformer.
- User-reported checkpoint reload verification: all 100 individual predictions and targets per model matched saved values within specified tolerance (rtol=1e-6, atol=1e-6 for predictions; exact equality for targets). All three metrics per model matched to eight printed decimal places without retraining.
- Independent inspection of exported ZIP: CRC integrity passed; 26 files (10 run artifacts, 16 figures). The two test target arrays are identical and contain 100 entries each. Recalculated RMSE, MAE and NASA score directly from both saved prediction CSV files, matching metrics.json at rtol=1e-12, atol=1e-12. History row counts and minimum validation MSE epochs match metrics.json.
- All eight archived text artifacts (config, history, metrics and predictions for each model) are preserved byte-for-byte, verified against original Git blob hashes before commit. comparison.csv is derived from metrics.json and parameter counts.

The checkpoint binaries were not independently reloaded during the archive audit. Colab output is the evidence for checkpoint reload success.

## Exploratory test-set observations

Signed error = predicted minus actual. CNN: mean +0.8362 cycles, 53 overestimates, 54 predictions within 10 cycles, 79 within 20. Transformer: mean +0.6396 cycles, 50 overestimates, 56 within 10 cycles, 83 within 20; smaller absolute error on 55 of 100 engines. One Transformer prediction is negative (-2.280831 cycles); baseline values are not clipped.

| Actual RUL range | Engines | CNN RMSE | Transformer RMSE |
|---|---:|---:|---:|
| 0–30 | 25 | 6.36 | 6.05 |
| 31–60 | 14 | 16.88 | 11.66 |
| 61–90 | 15 | 25.15 | 23.72 |
| 91–125 | 35 | 14.76 | 13.39 |
| Above 125 | 11 | 24.65 | 21.09 |

The 61–90 group accounts for 53.76% of CNN and 53.02% of Transformer NASA score. Both models underestimate all 11 targets above 125. These are exploratory observations on the official test set, not grounds for selecting a new configuration on that set. Evaluate any resulting hypotheses on separate validation data or independent datasets. No statistical superiority or operational safety conclusions follow from a single run on simulated data.

## Archive and artifacts

Original export: FD001_Baseline_Experiments.zip (retained separately by the project member; not stored in this Git commit).

SHA-256:
- Archive: c8c7f42edecf45665afd3f4052b113caec7d691820d96987bd4c96163e7a8354
- CNN best_model.pt: 9d294935c40f4e823ff2f735d26cb452d806096a5b9a0d74f0c44c74a4c2540c
- Transformer best_model.pt: 1aee81f59a1013297880fbe2ead5758f020ea6943ab10cae738dd38b03fe0b9e

Original run directories: cnn_fd001_seed42_f0xfwx33 and transformer_fd001_seed42_l7ffwug9. The export also contains eight plots in PNG and PDF: training curves, validation curves, actual vs predicted RUL, error distribution and four metric comparisons.

Each model directory here contains original config.json, history.csv, metrics.json and predictions.csv. Predictions are in test loader order (sorted engine order under existing preprocessing); explicit engine IDs are not exported. Config data_dir is the historical Colab path. The comparison table is in comparison.csv.

## Remaining work

Integrate LSTM, finish the integrated notebook, record data and environment provenance (dataset hashes, engine IDs, scaler parameters and full dependency versions), and repeat across predefined seeds on matched hardware. Preserve the original baseline protocol; document any methodological change separately.
