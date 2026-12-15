import torch
from torch.nn import functional as F
from ecgstudy.models.transformer import MultiHeadSelfAttention, naive_scaled_dot_product_attention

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
