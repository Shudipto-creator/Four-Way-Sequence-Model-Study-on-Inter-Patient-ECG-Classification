import torch
from ecgstudy.utils import set_seed

def test_set_seed_repeats_torch_random_stream():
    set_seed(123)
    first = torch.randn(8)
    set_seed(123)
    second = torch.randn(8)
    torch.testing.assert_close(first, second)
