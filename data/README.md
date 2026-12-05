# NASA C-MAPSS FD001

Source: [NASA C-MAPSS Aircraft Engine Simulator Data](https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data).

Download and extract the dataset, then place these files in this directory:

- `train_FD001.txt`: training trajectories to failure
- `test_FD001.txt`: truncated test trajectories
- `RUL_FD001.txt`: true remaining life at the last observed cycle for each test engine

The raw training and test files contain whitespace-separated columns: engine ID, cycle, three operating settings, and 21 sensor measurements.

Keep raw files out of Git. The shared preprocessing module will define engine-wise validation splits, feature selection, normalization and windowing. The official test labels are reserved for final evaluation.
