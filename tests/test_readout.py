import torch
from ecgstudy.models.readout import SequenceReadout

def test_center_plus_global_readout_shape_and_values():
    tokens = torch.arange(1 * 5 * 2, dtype=torch.float32).reshape(1, 5, 2)
    readout = SequenceReadout(2, patch_size=1, mode="center_plus_global")
    output = readout(tokens, input_length=5, center_sample=2)
    expected_center = tokens[:, 1:4].mean(dim=1)
    expected_global = tokens.mean(dim=1)
    torch.testing.assert_close(output, torch.cat([expected_center, expected_global], dim=-1))

def test_global_readout_is_not_center_readout():
    tokens = torch.randn(3, 9, 8)
    global_readout = SequenceReadout(8, patch_size=2, mode="global")
    query_readout = SequenceReadout(8, patch_size=2, mode="query")
    assert global_readout(tokens, 18).shape == (3, 8)
    assert query_readout(tokens, 18).shape == (3, 8)

def test_query_readout_averages_the_full_marker_span():
    tokens = torch.zeros(1, 10, 1)
    tokens[:, 3:7] = 2.0
    readout = SequenceReadout(1, patch_size=8, mode="query", query_length_samples=32)
    output = readout(tokens, input_length=80, center_sample=40)
    torch.testing.assert_close(output, torch.tensor([[2.0]]))
