"""Bidirectional LSTM baseline and explicit cell equations for verification."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class ManualLSTMCell(nn.Module):
    """Single LSTM cell using PyTorch's i, f, g, o gate ordering."""
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.weight_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.bias_ih = nn.Parameter(torch.empty(4 * hidden_size))
        self.bias_hh = nn.Parameter(torch.empty(4 * hidden_size))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_ih)
        nn.init.orthogonal_(self.weight_hh)
        nn.init.zeros_(self.bias_ih)
        nn.init.zeros_(self.bias_hh)

    def forward(self, x, state):
        h, c = state
        gates = F.linear(x, self.weight_ih, self.bias_ih)
        gates = gates + F.linear(h, self.weight_hh, self.bias_hh)
        i, f, g, o = gates.chunk(4, dim=-1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

class BiLSTMEncoder(nn.Module):
    def __init__(
        self, d_model: int = 128, hidden_per_direction: int = 112,
        layers: int = 2, dropout: float = 0.1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_model, hidden_size=hidden_per_direction, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.projection = nn.Linear(2 * hidden_per_direction, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_aux: bool = False):
        output, _ = self.lstm(x)
        output = self.dropout(self.projection(output))
        if return_aux:
            return output, {}
        return output
