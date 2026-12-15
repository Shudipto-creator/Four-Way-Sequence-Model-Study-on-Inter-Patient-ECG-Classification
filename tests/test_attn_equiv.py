import torch
from torch.nn import functional as F
from ecgstudy.models.transformer import (
    MultiHeadSelfAttention, TransformerEncoder, naive_scaled_dot_product_attention,
)

def test_naive_attention_matches_torch_sdpa():
    torch.manual_seed(11)
    q, k, v = [torch.randn(2, 4, 13, 8) for _ in range(3)]
    naive = naive_scaled_dot_product_attention(q, k, v)
    fused = F.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(naive, fused, atol=1e-5, rtol=1e-5)

def test_attention_modules_match_when_dropout_is_disabled():
    torch.manual_seed(2)
    naive = MultiHeadSelfAttention(32, 4, dropout=0.0, backend="naive").eval()
    fused = MultiHeadSelfAttention(32, 4, dropout=0.0, backend="sdpa").eval()
    fused.load_state_dict(naive.state_dict())
    x = torch.randn(2, 17, 32)
    torch.testing.assert_close(naive(x), fused(x), atol=1e-5, rtol=1e-5)



def test_transformer_encoder_returns_layer_attention_maps():
    torch.manual_seed(21)
    model = TransformerEncoder(
        d_model=16, layers=2, heads=4, ffn_multiplier=2,
        dropout=0.0, backend="sdpa",
    ).eval()
    x = torch.randn(2, 12, 16)
    with torch.no_grad():
        encoded, aux = model(x, return_aux=True)
    assert encoded.shape == x.shape
    assert len(aux["attention_maps"]) == 2
    assert aux["attention_maps"][-1].shape == (2, 4, 12, 12)
    assert torch.isfinite(aux["attention_maps"][-1]).all()
