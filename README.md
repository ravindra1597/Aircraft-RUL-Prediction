# Aircraft-RUL-Prediction

Comparative deep learning for aircraft engine remaining useful life (RUL) prediction using NASA C-MAPSS FD001.

## Objective

Compare a 1D CNN, an LSTM, and a lightweight Transformer on the same multivariate sensor sequences. Predict remaining engine life in flight cycles and compare RMSE, MAE, and the NASA asymmetric scoring function.

## Team

- Ravi (@ravindra1597) — Transformer
- Parth (@parthvaja) — CNN or LSTM
- Garrett (@grent1101) — remaining model architecture

CNN/LSTM assignments are to be confirmed by the team.

## Repository layout

- `data/`: dataset placement instructions (raw data is not tracked)
- `models/`: independent PyTorch model implementations
- `preprocessing.py`: common data preparation
- `train.py`: common training pipeline
- `evaluate.py`: common metrics and comparisons
- `main.ipynb`: shared execution and results notebook

## Proposed experimental starting points

These settings are provisional and subject to team agreement: FD001, 80/20 training/validation split by engine ID, official test set, 30-cycle windows, training RUL cap of 125 cycles, training-only feature selection and standardization, seed 42, AdamW, learning rate 0.001, MSE loss, batch size 64, and 30 epochs. Model-specific tuning may follow the shared baseline. The official test set should be reserved for final evaluation.

## Setup

From the repository root:

```bash
python -m pip install -r requirements.txt
```

See [data/README.md](data/README.md) for the dataset. The code modules and notebook are scaffolds until implementation is complete.

## Collaboration

Develop each model on a separate branch and use pull requests to integrate changes. Agree on the shared data interface and metrics before model integration. Do not commit raw datasets, checkpoints, or credentials.

Presentation: December 7, 2026. Planned final submission: December 15, 2026.

This is an academic benchmark on simulated engine degradation data, not an operational aviation maintenance or safety system.
