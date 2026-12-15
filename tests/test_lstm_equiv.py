import torch
from torch import nn
from ecgstudy.models.lstm import ManualLSTMCell

def test_manual_lstm_cell_matches_pytorch_lstm_cell():
    torch.manual_seed(5)
    input_size, hidden_size, batch = 7, 5, 4
    reference = nn.LSTMCell(input_size, hidden_size)
    manual = ManualLSTMCell(input_size, hidden_size)
    with torch.no_grad():
        manual.weight_ih.copy_(reference.weight_ih)
        manual.weight_hh.copy_(reference.weight_hh)
        manual.bias_ih.copy_(reference.bias_ih)
        manual.bias_hh.copy_(reference.bias_hh)
    x = torch.randn(batch, input_size)
    h = torch.randn(batch, hidden_size)
    c = torch.randn(batch, hidden_size)
    h_ref, c_ref = reference(x, (h, c))
    h_manual, c_manual = manual(x, (h, c))
    torch.testing.assert_close(h_manual, h_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(c_manual, c_ref, atol=1e-6, rtol=1e-6)
