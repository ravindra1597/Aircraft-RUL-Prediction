import torch.nn as nn


# Methodology: the LSTM reads 30 cycles of 14 sensors in order, keeps its memory
# after the last cycle, turns it into one number, and scales it by 125 to predict
# the engine's remaining cycles.
class LSTMRUL(nn.Module):

    def __init__(self, in_features=14, seq_len=30, hidden_size=64,
                 num_layers=2, dropout=0.2, output_scale=125.0):
        """
        in_features   number of sensors per cycle (14 after preprocessing)
        seq_len       cycles per window (30); not needed by an LSTM, but
                      train.py passes it to every model
        hidden_size   size of the LSTM's memory (64 numbers)
        num_layers    how many LSTM layers are stacked (2)
        dropout       fraction of values randomly zeroed during training,
                      to reduce overfitting (0.2 = 20%)
        output_scale  what the final number is multiplied by (125, the RUL cap)
        """
        super().__init__()
        if output_scale <= 0:
            raise ValueError("output_scale must be positive")

        # Step 1: the stacked LSTM.
        # batch_first=True means the input is (batch, cycles, sensors).
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Step 3: dropout, then one linear layer: 64 numbers -> 1 number.
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

        # Step 4: Multiply by Output Scale
        self.output_scale = float(output_scale)

    def forward(self, x):
        # x: (batch, 30 cycles, 14 sensors)

        # Step 1: read all 30 cycles. all_steps holds the memory after EVERY cycle.
        all_steps, _ = self.lstm(x)                # (batch, 30, 64)

        # Step 2: keep only the memory after the last cycle.
        summary = all_steps[:, -1, :]              # (batch, 64)

        # Step 3: summary -> one number per engine window.
        fraction = self.head(self.dropout(summary))  # (batch, 1)

        # Step 4: scale to cycles and drop the extra dimension.
        rul = fraction.squeeze(-1) * self.output_scale  # (batch,)
        return rul
