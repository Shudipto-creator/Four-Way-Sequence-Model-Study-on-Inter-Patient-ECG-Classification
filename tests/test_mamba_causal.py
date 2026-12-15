import torch
from ecgstudy.models.mamba import SelectiveSSM

def test_selective_ssm_fallback_is_causal():
    torch.manual_seed(9)
    model = SelectiveSSM(d_model=8, d_state=4, d_conv=3, expand=1.0).eval()
    first = torch.randn(1, 20, 8)
    changed = first.clone()
    changed[:, 10:] = torch.randn_like(changed[:, 10:]) * 10
    with torch.no_grad():
        a = model(first)
        b = model(changed)
    torch.testing.assert_close(a[:, :10], b[:, :10], atol=1e-6, rtol=1e-6)
