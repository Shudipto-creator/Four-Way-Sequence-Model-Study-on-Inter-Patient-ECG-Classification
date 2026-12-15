import math
import torch
import torch.nn.functional as F
from ecgstudy.models.local_attention import SummaryAttention

def test_summary_attention_matches_explicit_pooled_kv():
    torch.manual_seed(12)
    model = SummaryAttention(12, attention_dim=8, heads=2, summary_tokens=3, pool="mean").eval()
    x = torch.randn(2, 11, 12)
    actual = model(x)
    b, length, _ = x.shape
    pooled = F.adaptive_avg_pool1d(x.transpose(1, 2), 3).transpose(1, 2)
    q = model.query(x).view(b, length, 2, 4).transpose(1, 2)
    kv = model.key_value(pooled).view(b, 3, 2, 2, 4)
    k, v = kv.unbind(2)
    k, v = k.transpose(1, 2), v.transpose(1, 2)
    weights = (q @ k.transpose(-2, -1) / math.sqrt(4)).softmax(dim=-1)
    expected = (weights @ v).transpose(1, 2).contiguous().view(b, length, 8)
    expected = model.output(expected)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
