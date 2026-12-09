"""PyTorch model architectures for energy forecasting."""

import torch.nn as nn


class EnergyRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        sequence_output, hidden_state = self.rnn(x)
        last_output = sequence_output[:, -1, :]
        return self.output(last_output)


class EnergyLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        sequence_output, (hidden_state, cell_state) = self.lstm(x)
        last_output = sequence_output[:, -1, :]
        return self.output(last_output)
