import math
import torch
from ecgstudy.models.local_attention import LocalAttention

def test_local_attention_matches_explicit_masked_reference():
    torch.manual_seed(4)
    model = LocalAttention(d_model=12, attention_dim=8, heads=2, radius=2).eval()
    x = torch.randn(2, 7, 12)
    actual = model(x)
    b, length, _ = x.shape
    qkv = model.qkv(x).view(b, length, 3, model.heads, model.head_dim)
    q, k, v = qkv.unbind(2)
    q, k, v = [z.transpose(1, 2) for z in (q, k, v)]
    scores = q @ k.transpose(-2, -1) / math.sqrt(model.head_dim)
    pos = torch.arange(length)
    mask = (pos[:, None] - pos[None, :]).abs() > model.radius
    scores = scores.masked_fill(mask.view(1, 1, length, length), torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1)
    reference = (weights @ v).transpose(1, 2).contiguous().view(b, length, -1)
    reference = model.output(reference)
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
