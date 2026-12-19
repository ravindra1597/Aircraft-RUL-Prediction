# FD001 shared-pipeline baseline — final three-model report

## Provenance and protocol

CNN and Transformer: Google Colab, December 9, 2026, source commit `c5f9f1ae635c7eb0f638218fcb837f9b67a04513`. LSTM: December 19, 2026, source commit `b6d856e01bec08a8491abc5b01debcef87d2be06`. All used Tesla T4 GPU, PyTorch 2.14.1+cu130, training and split seeds 42, four CPU threads, and the fixed common configuration. Runs occurred in separate sessions. The original CNN/Transformer and preliminary LSTM CPU records are retained; the CPU run is not used in the GPU comparison.

Data: FD001 from the [DemetraAS/C-MAPSS mirror](https://github.com/DemetraAS/C-MAPSS). 20,631 training rows, 13,096 test rows, 100 RUL labels. Training-only min-max scaling, 14 sensors, stride-one 30-cycle windows, engine-disjoint 80/20 split, capped train/validation targets (125) and uncapped test targets. Final window per official test engine. Dataset hashes and split IDs are in [NOTEBOOK_VALIDATION.md](NOTEBOOK_VALIDATION.md); LSTM verification and notebook session hashes agree, but original CNN/Transformer training-time hashes and equivalence to NASA original archive are not established.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -u train.py --model cnn --seed 42 --split-seed 42 --device cuda --threads 4 --evaluate-test
python -u train.py --model lstm --seed 42 --split-seed 42 --device cuda --threads 4 --evaluate-test
python -u train.py --model transformer --seed 42 --split-seed 42 --device cuda --threads 4 --evaluate-test
```

Place FD001 raw files in data/ first. For development omit --evaluate-test; select using validation only. All runs used MSE, Adam, batch 256, initial LR 0.001, up to 100 epochs, scheduler patience 5/factor 0.5, early stopping patience 10 and gradient clipping 1.0. Checkpoint selected by minimum validation MSE. LSTM output scaling is part of its fixed architecture; see [preliminary CPU report](../lstm/README.md) for design and attribution.

## Results

| Metric | CNN | LSTM | Transformer |
|---|---:|---:|---:|
| Validation RMSE (cycles) | 13.8703 | **11.6770** | 12.0121 |
| Test RMSE (cycles) | 16.9698 | 15.2680 | **14.9751** |
| Test MAE (cycles) | 12.8402 | **11.2074** | 11.7729 |
| NASA score (sum) | 592.6649 | 440.5359 | **389.3714** |
| Parameters | **24,993** | 53,825 | 67,969 |
| Best epoch | 95 | 40 | 23 |
| Epochs run | 100 | 50 | 33 |
| Training seconds | 35.9388 | **18.5665** | 19.8885 |

The LSTM achieved the lowest validation RMSE and test MAE, whereas the Transformer achieved the lowest test RMSE and NASA score. The CNN had the fewest trainable parameters. Relative to CNN, LSTM reduced validation RMSE by 15.81% and test MAE by 12.72%; Transformer reduced test RMSE by 11.75% and NASA score by 34.30%. These are descriptive single-seed observations, not evidence of statistical superiority. Training durations were observed in separate Colab sessions on the same GPU type, not a controlled timing or inference benchmark.

## Verification and artifacts

- Colab logs on December 19: 14/14 synthetic CPU unit tests passed in 6.044 s, including all three models.
- Colab checkpoint reload checks reproduced all 100 predictions per model within rtol/atol 1e-6 and exact targets; all three LSTM metrics matched to eight printed decimal places without retraining. Earlier CNN and Transformer reload checks likewise passed.
- Three-model recorded notebook executed 11 code cells with no errors and produced 9 PNG and 9 PDF figures, 12 original CSV/JSON records, comparison.csv and session_manifest.json.
- Direct archive audit: CRC checks passed for FD001_Baseline_Experiments.zip, FD001_LSTM_GPU_Verified.zip and fd001_notebook_q2pfkqa5.zip. All 12 record files in the notebook export match the original respective experiment archives byte-for-byte. Recalculation from 300 predictions gives the recorded nine test metrics. No checkpoint binaries were independently reloaded during this archive audit; Colab logs establish reload checks.
- The comparison CSV is derived from the original config and metrics files. Prediction order is sorted test engine order; engine IDs are not separately exported in predictions.csv.
- Original run directories: cnn_fd001_seed42_f0xfwx33, lstm_fd001_seed42_7e51vkg1, transformer_fd001_seed42_l7ffwug9. Keep original archives and checkpoint binaries separately, not in Git.

## Exploratory test error observations

Signed error = predicted minus actual. These observations are computed from the saved predictions, not used for model selection.

| Quantity | CNN | LSTM | Transformer |
|---|---:|---:|---:|
| Mean signed error (cycles) | +0.8362 | +2.0617 | +0.6396 |
| Overestimates (out of 100) | 53 | 57 | 50 |
| Within 10 cycles | 54 | 58 | 56 |
| Within 20 cycles | 79 | 80 | 83 |
| Negative predictions | 0 | 0 | 1 |

No prediction clipping was applied. Any hypotheses discovered on the test set require separate validation. A single seed on simulated FD001 does not establish statistical superiority or operational maintenance safety.

## Next research steps

Predefine multiple seeds and subsets, quantify uncertainty, analyze generalization and inference cost, record scaler parameters and pin the full environment. The fixed course baseline remains unchanged.
