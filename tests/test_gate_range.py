import torch
from ecgstudy.models.hybrid import GatedMambaAttentionBlock

def test_hybrid_gate_is_bounded_and_shapes_are_preserved():
    torch.manual_seed(13)
    block = GatedMambaAttentionBlock(
        d_model=16, d_state=4, d_conv=3, mamba_expand=1.0,
        attention_dim=8, attention_heads=2, local_radius=2,
        summary_tokens=4, dropout=0.0, implementation="fallback",
    ).eval()
    x = torch.randn(2, 9, 16)
    with torch.no_grad():
        output, aux = block(x, return_aux=True)
    assert output.shape == x.shape
    assert torch.all(aux["gate"] >= 0)
    assert torch.all(aux["gate"] <= 1)
    assert torch.isfinite(output).all()
    assert set(aux["mamba_delta"]) == {"delta_forward", "delta_backward"}
    assert aux["mamba_delta"]["delta_forward"].shape[:2] == x.shape[:2]
