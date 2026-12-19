# Integrated notebook validation — FD001

## Final three-model update — December 19, 2026

The earlier December 12 two-model validation is preserved below as historical context. At source checkout `b6d856e01bec08a8491abc5b01debcef87d2be06`, the LSTM GPU experiment was trained with the same fixed configuration and its four original text artifacts staged locally in `experiments/fd001_baseline/lstm/`. Colab unit tests passed 14/14 in 6.044 s. The LSTM checkpoint reload matched all 100 saved predictions (rtol/atol 1e-6), exact targets, and all three metrics to eight printed decimals. Dataset SHA-256 hashes in the LSTM verification archive match the three-model notebook manifest and the December 12 session fingerprints below. Original CNN/Transformer training-time fingerprints remain unknown.

The three-model recorded-mode execution completed all 11 code cells with zero errors on Tesla T4 / PyTorch 2.14.1+cu130. Executed file: `runs/main_executed_three_models.ipynb`; export: `runs/fd001_notebook_q2pfkqa5.zip`. The 37 ZIP entries include five directories and 32 files: 12 original experiment records, 18 figures (nine PNG and nine PDF), comparison.csv and session_manifest.json. All three uploaded archives passed CRC; all 12 text records match the respective original GPU archives byte-for-byte. The nine test metrics were independently recalculated from the archived predictions. Current dataset hashes and engine split IDs agree with the previous recorded manifest below. `current_checkout_commit` is null for the ZIP checkout; `test_evaluated: true` describes recorded predictions, not fresh inference.

The revised notebook removes interim LSTM skip paths and updates narrative for the final comparison; its final committed revision still needs a clean-checkout execution check. Fresh three-model notebook training has not yet been independently tested; the earlier two-model fresh validation and standalone LSTM GPU run are distinct evidence. No independent checkpoint reload was performed during the archive audit.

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

## Historical two-model validation — December 12, 2026

## Scope and provenance

Validation completed in Google Colab on December 12, 2026, as reported by the project member's execution logs. Notebook source: `main.ipynb` at commit `b524748250039fbf300783c721c264b9b12412ee` on `ravi/integrated-notebook`. Baseline records are inherited from `ravi/shared-pipeline`; historical training source commit: `c5f9f1ae635c7eb0f638218fcb837f9b67a04513`. See [baseline integration report](README.md).

Both execution modes passed using a Tesla T4 GPU and PyTorch 2.14.1+cu130. The notebook contains 23 cells (11 code, 12 markdown). Recorded mode reads existing experiment artifacts; training mode invokes the shared trainer with test inference disabled. CNN and Transformer were available; LSTM was explicitly skipped because its implementation was pending.

The evidence below is based on the reported Colab outputs and assertions, not a separate rerun by the report author. The earlier standalone test run passed all 14 unit tests; they were not rerun during these notebook executions.

## 1. Recorded mode

- All 11 code cells executed, with zero execution errors.
- Shared preprocessing succeeded with the dimensions below.
- Both recorded models passed the notebook's configuration, history, target-order and metric checks.
- LSTM was explicitly reported as unavailable.
- Executed notebook: `main_executed_recorded.ipynb`.
- Export: `runs/fd001_notebook_zsqp50c6.zip`; ZIP CRC check passed.
- Export contained 28 files: eight original per-model CSV/JSON records, nine PNG figures, nine PDF figures, comparison.csv and session_manifest.json.
- No new training was performed. The test metrics and predictions are historical recorded results; manifest `test_evaluated: true` indicates the selected records contain test predictions, not that recorded mode ran fresh test inference.
- Binary checkpoints are not included in the recorded-mode export; retain the original baseline archive separately.

## 2. Dataset provenance and preprocessing

Source: public C-MAPSS FD001 mirror used by the notebook. Current-session row counts and SHA-256 fingerprints from the recorded-mode manifest:

| File | Rows | SHA-256 |
|---|---:|---|
| train_FD001.txt | 20,631 | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| test_FD001.txt | 13,096 | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| RUL_FD001.txt | 100 | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |

These identify the files present during notebook validation. They do not retroactively establish the hashes of the historical baseline data or equivalence to NASA's original archive.

| Split | Engines | Input shape | Target shape |
|---|---:|---|---|
| Training | 80 | (14241, 30, 14) | (14241,) |
| Validation | 20 | (3490, 30, 14) | (3490,) |
| Official test | 100 | (100, 30, 14) | (100,) |

Training/validation split seed: 42. The exact engine IDs reconstructed from the current dataset by the notebook are:

- Training (80): 2, 3, 4, 6, 7, 8, 9, 10, 12, 14, 15, 16, 17, 18, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 33, 35, 36, 37, 38, 39, 41, 42, 43, 44, 47, 48, 49, 50, 51, 52, 53, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 72, 73, 75, 76, 79, 80, 82, 83, 85, 86, 87, 88, 89, 90, 92, 93, 94, 95, 96, 97, 98, 99, 100.
- Validation (20): 1, 5, 11, 13, 19, 23, 31, 32, 34, 40, 45, 46, 54, 71, 74, 77, 78, 81, 84, 91.

The two sets are disjoint and together cover engine IDs 1–100. These are IDs from the training dataset; test IDs belong to a separate set. Shared preprocessing fits min–max scaling on the training engines only; train/validation RUL labels are capped at 125 cycles, official test labels are uncapped. Input windows have 30 cycles and 14 sensor features.

## 3. Fresh training mode (validation only)

An in-memory copy of the notebook was changed from `MODE = "recorded"` to `MODE = "train"`; `EVALUATE_TEST = False` remained unchanged. The tracked notebook and baseline records were not modified by the test.

Both models were trained from scratch with the fixed baseline configuration, training seed 42 and split seed 42. The notebook completed successfully.

| Metric | CNN historical | CNN fresh | Transformer historical | Transformer fresh |
|---|---:|---:|---:|---:|
| Best validation RMSE | 13.870279059770745 | 13.870279059770745 | 12.012098206160168 | 12.012098206160168 |
| Best epoch | 95 | 95 | 23 | 23 |
| Epochs run | 100 | 100 | 33 | 33 |
| Training seconds | 35.93877104699999 | 34.929905674 | 19.888540938000006 | 20.091956177000043 |

Fresh run directories:
- `runs/cnn_fd001_seed42_haleompq`
- `runs/transformer_fd001_seed42_5vynbs4z`

The subsequent Colab verification compared each full historical and fresh training history using `pd.testing.assert_frame_equal(original, fresh, check_exact=True)`. Both passed. This establishes equality of the parsed CSV data frames, including logged epoch, train MSE, validation MSE, validation RMSE and post-scheduler learning rate. It does not assert binary equality of checkpoint weights or serialized CSV bytes.

For both fresh runs, assertions confirmed:
- `config["evaluate_test"] is False`;
- `predictions.csv` is absent;
- no keys beginning with `test_` exist in metrics.json;
- `best_model.pt` exists.

Test plots were skipped. Raw test arrays are prepared by the shared loader, but the fresh trainer does not perform test inference with this flag disabled.

Executed notebook: `main_executed_training.ipynb`. Export: `runs/fd001_notebook_8se8qeqb.zip`. ZIP CRC check passed. Manifest mode was train and test_evaluated was false. Export contained 18 files: eight per-model artifacts (two checkpoints and six CSV/JSON records), four PNG figures, four PDF figures, comparison.csv and session_manifest.json. No test predictions were exported.

## 4. Reproduce the notebook checks

Use the repository checkout containing the notebook and baseline records; install requirements and nbformat/nbclient if necessary. Place FD001 files in data/ for preprocessing and fresh training.

```python
from pathlib import Path
import nbformat
from nbclient import NotebookClient

source = Path("main.ipynb").resolve()
for mode in ("recorded", "train"):
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    setup = next(c for c in notebook.cells
                 if c.cell_type == "code" and 'MODE = "recorded"' in c.source)
    if mode == "train":
        setup.source = setup.source.replace('MODE = "recorded"', 'MODE = "train"', 1)
    assert "EVALUATE_TEST = False" in setup.source
    NotebookClient(notebook, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(source.parent)}}).execute()
    nbformat.write(notebook, source.parent / f"main_executed_{mode}.ipynb")
```

Fresh runs and archives get unique names. Use the paths printed by that execution rather than assuming the names above. Verify both modes' archives, compare parsed fresh histories to the baseline records, and confirm the validation-only artifact checks above. Exact numerical equality is not guaranteed on other hardware or software versions.

## 5. Limitations and remaining work

- The report documents observed same-seed repeatability, not statistical superiority or cross-platform determinism.
- Fresh checkpoints were checked for existence only; they were not reloaded or compared weight-for-weight in this validation. Historical checkpoints were separately reloaded successfully in the earlier Colab test.
- The recorded manifest's current_checkout_commit is null because the repository was downloaded as a GitHub ZIP without .git metadata. The source commit above is identified by the downloaded directory and branch record, not a successful in-notebook git command.
- Current dataset fingerprints and reconstructed split IDs are documented; historical dataset fingerprints, normalization statistics, and complete dependency/environment pinning remain outstanding.
- Figure counts and archive integrity were verified, not independent visual inspection of every newly exported figure.
- At this earlier validation date, LSTM integration and the three-model comparison were pending; see the final update above. The notebook is an academic benchmark on simulated data, not operational aviation safety validation.

Do not overwrite the original two-model baseline results or tune models using the official test set. Keep the executed notebooks, ZIP archives and checkpoints separately from source control unless the team agrees otherwise.
