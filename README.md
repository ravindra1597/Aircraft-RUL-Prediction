# Aircraft Engine Remaining Useful Life Prediction

**DATA 621 — Group Final Project | University of Maryland, Baltimore County (UMBC)**

A comparative deep learning framework for aircraft engine Remaining Useful Life (RUL) prediction using the NASA C-MAPSS FD001 dataset and PyTorch.

## 1. Project Overview

This project investigates the effectiveness of three deep learning architectures for predicting the remaining useful life of simulated aircraft turbofan engines from multivariate sensor measurements:

- One-Dimensional Convolutional Neural Network (1D CNN)
- Long Short-Term Memory Network (LSTM)
- Transformer Encoder

The architectures are compared using shared preprocessing, training configurations, validation procedures and evaluation metrics to support consistent and reproducible experimentation.

## 2. Team Members

| Member | GitHub | Contributions |
|---|---|---|
| Ravindranath Sedidi | [@ravindra1597](https://github.com/ravindra1597) | Transformer, shared training and evaluation pipeline, integration testing, experiment tracking and integrated notebook |
| Parth Vaja | [@parthvaja](https://github.com/parthvaja) | Dataset preprocessing and CNN architecture |
| Garrett Rent | [@grent1101-person](https://github.com/grent1101-person) | LSTM architecture and preliminary CPU experiment |

## 3. Dataset

The project uses the FD001 subset of the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset.

| Characteristic | Value |
|---|---:|
| Training engines | 100 |
| Test engines | 100 |
| Training observations | 20,631 |
| Test observations | 13,096 |
| Operating conditions | 1 |
| Original sensor measurements | 21 |
| Selected sensor features | 14 |
| Sliding-window length | 30 cycles |

The training dataset contains simulated run-to-failure trajectories, while test trajectories are truncated before failure.

See [dataset preparation instructions](data/README.md).

## 4. Shared Preprocessing

All architectures use the same preprocessing pipeline:

1. Calculate remaining useful life from training engine trajectories.
2. Apply a training and validation RUL cap of 125 cycles.
3. Remove seven near-constant sensors and three operating settings.
4. Split training engines into 80 training and 20 validation engines.
5. Fit min-max normalization using training engines only.
6. Generate sliding windows containing 30 cycles and 14 sensor features.
7. Use the final window of each official test engine for evaluation.

Official test RUL targets remain uncapped.

| Split | Input dimensions | Target dimensions |
|---|---|---|
| Training | (14241, 30, 14) | (14241,) |
| Validation | (3490, 30, 14) | (3490,) |
| Test | (100, 30, 14) | (100,) |

## 5. Model Architectures

### 1D CNN

Uses temporal convolutional layers to extract local degradation patterns from multivariate sensor sequences, followed by temporal mean pooling and scalar regression.

Trainable parameters: 24,993.

### LSTM

Two stacked LSTM layers (64 hidden units each), dropout 0.2, final time-step hidden representation, dropout and linear scalar head; output scaled by 125 to predict RUL in cycles.

Trainable parameters: 53,825. See [Garrett's preliminary CPU experiment](experiments/lstm/README.md) for the model design and AI-assistance disclosure.

### Transformer

Uses feature projection, sinusoidal positional encoding, multi-head self-attention, Transformer encoder layers and temporal mean pooling to estimate RUL.

Trainable parameters: 67,969.

All implemented models follow the shared interface:

- Input: `(batch, sequence_length, in_features)`
- Output: `(batch,)`

## 6. Experimental Configuration

| Hyperparameter | Value |
|---|---|
| Training seed | 42 |
| Engine split seed | 42 |
| Window size | 30 |
| Training/validation RUL cap | 125 |
| Batch size | 256 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | Mean Squared Error |
| Maximum epochs | 100 |
| Early stopping patience | 10 |
| LR scheduler | ReduceLROnPlateau |
| Scheduler patience | 5 |
| LR reduction factor | 0.5 |
| Gradient clipping | 1.0 |

Model checkpoints are selected using minimum validation MSE. Official test evaluation is explicitly enabled only for fixed final configurations.

## 7. Evaluation Metrics

Model performance is evaluated using:

- **RMSE:** Root Mean Squared Error, measured in cycles.
- **MAE:** Mean Absolute Error, measured in cycles.
- **NASA score:** An asymmetric penalty function that penalizes RUL overestimation more strongly than an equally sized underestimation.

Lower values indicate better performance for all three metrics.

## 8. Experimental Results

The fixed seed-42 runs used a Tesla T4 GPU and PyTorch 2.14.1+cu130, in separate Google Colab sessions (CNN and Transformer: December 9; LSTM: December 19, 2026). All three shared the same recorded experimental configuration and test target order.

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

The preliminary LSTM CPU run is retained separately; it is not included in the GPU comparison.

## 9. Repository Structure

```text
Aircraft-RUL-Prediction/
├── data/
│   └── README.md
├── models/
│   ├── cnn.py
│   ├── lstm.py
│   └── transformer.py
├── experiments/
│   ├── transformer/
│   ├── lstm/  # preliminary CPU experiment
│   └── fd001_baseline/
│       ├── cnn/
│       ├── lstm/
│       ├── transformer/
│       ├── comparison.csv
│       ├── README.md
│       └── NOTEBOOK_VALIDATION.md
├── scripts/
│   ├── cnn_quickrun.py
│   └── transformer_quickrun.py
├── tests/
│   ├── test_evaluate.py
│   └── test_train.py
├── preprocessing.py
├── train.py
├── evaluate.py
├── main.ipynb
├── requirements.txt
└── README.md
```

## 10. Installation and Execution

From the repository root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the three FD001 dataset files in the `data/` directory.

### Run automated tests

```bash
python -m unittest discover -s tests -v
```

### Train models using validation only

```bash
python train.py --model cnn --device auto
python train.py --model lstm --device auto
python train.py --model transformer --device auto
```

### Reproduce fixed baseline test experiments

```bash
python train.py --model cnn --device auto --evaluate-test
python train.py --model lstm --device auto --evaluate-test
python train.py --model transformer --device auto --evaluate-test
```

Use validation-only mode during model development and hyperparameter selection.

## 11. Integrated Notebook

The primary execution notebook is [main.ipynb](main.ipynb).

It supports two execution modes:

| Mode | Purpose |
|---|---|
| Recorded (`MODE = "recorded"`) | Load, verify and visualize existing experimental results without retraining |
| Train (`MODE = "train"`) | Execute fresh model training using the shared pipeline |

Open the notebook from the repository root and run all cells. Fresh training defaults to validation-only evaluation. Test evaluation must be explicitly enabled with `EVALUATE_TEST = True` for a fixed final configuration.

All three architectures and baseline directories are required. The notebook automatically generates comparison tables, learning curves, prediction plots when test predictions are available, error distributions and exportable experimental records.

## 12. Experiment Tracking and Reproducibility

Each training run saves:

- `config.json`
- `history.csv`
- `metrics.json`
- `best_model.pt`
- `predictions.csv` — when test evaluation is enabled

Completed verification includes:

- All 14 automated unit tests passed in Colab.
- Successful CNN, LSTM and Transformer training on actual FD001 data.
- Colab checkpoint reload verification for all three models (100 test predictions each, rtol/atol 1e-6; exact target equality).
- Three-model recorded-mode notebook execution: 11 code cells, zero errors.
- Earlier fresh validation-only notebook execution for CNN and Transformer, with exact equality of parsed historical and fresh training histories; fresh three-model notebook training has not yet been independently verified.
- Current dataset fingerprinting using SHA-256.
- Documentation of exact engine split IDs.
- Experimental archive integrity verification.

Detailed records:

- [FD001 baseline integration report](experiments/fd001_baseline/README.md)
- [Notebook validation report](experiments/fd001_baseline/NOTEBOOK_VALIDATION.md)
- [Experimental comparison CSV](experiments/fd001_baseline/comparison.csv)

Raw datasets, credentials, binary checkpoints and generated run directories are not committed to Git. Retain the exported archives separately.

## 13. Limitations and Future Research

The current experiments are limited to FD001 and a single training seed. The observed results do not establish statistically significant superiority across datasets or execution environments.

Dataset fingerprints are recorded for the LSTM verification session and three-model notebook session; original CNN and Transformer training-time fingerprints remain unknown. Fresh checkpoint existence was verified, but the fresh weights were not compared weight-for-weight with the historical checkpoints. Training duration also depends on stopping epoch and is not a direct measure of inference efficiency.

Future research directions include:

- Multi-seed experiments and statistical uncertainty.
- Evaluation across FD002, FD003 and FD004.
- Robustness and generalization analysis.
- Degradation-stage-dependent prediction performance.
- Investigation of RUL target capping.
- Computational efficiency and inference latency.
- Uncertainty-aware RUL prediction.

These extensions are separate from the fixed course baseline experiments.

## 14. References

- [NASA C-MAPSS Aircraft Engine Simulator Data](https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data)
- [PyTorch](https://pytorch.org/)
- [C-MAPSS dataset mirror](https://github.com/DemetraAS/C-MAPSS)

---

This project is an academic benchmark using simulated aircraft engine degradation data. It is not a validated operational aviation maintenance or safety system.
