import torch
from ecgstudy.models.mamba import BidirectionalMambaMixer, SelectiveSSM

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



def test_selective_ssm_returns_positive_finite_delta_values():
    torch.manual_seed(3)
    model = SelectiveSSM(d_model=8, d_state=4, d_conv=3, expand=1.0).eval()
    x = torch.randn(2, 12, 8)
    with torch.no_grad():
        output, aux = model(x, return_aux=True)
    delta = aux["delta"]
    assert output.shape == x.shape
    assert delta.shape == (2, 12, model.d_inner)
    assert torch.isfinite(delta).all()
    assert torch.all(delta > 0)


def test_bidirectional_mamba_returns_aligned_forward_and_reverse_deltas():
    torch.manual_seed(14)
    model = BidirectionalMambaMixer(
        d_model=8, d_state=4, d_conv=3, expand=1.0,
        implementation="fallback", bidirectional=True,
    ).eval()
    x = torch.randn(2, 15, 8)
    with torch.no_grad():
        output, aux = model(x, return_aux=True)
    assert output.shape == x.shape
    assert aux["delta_forward"].shape == aux["delta_backward"].shape
    assert aux["delta_forward"].shape[:2] == x.shape[:2]
