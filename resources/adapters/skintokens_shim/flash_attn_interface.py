"""SkinTokens (VAST-AI, MIT) asks for flash-attention 3 or 2, which have no build for this GPU (RTX 5090, sm_120) in its
pinned environment. This module answers its ``flash_attn_func`` calls with PyTorch's own attention (scaled dot product,
the same mathematics). Inputs and output are flash-attention's layout: (batch, length, heads, head size)."""
import torch
import torch.nn.functional as F


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, *args, **kwargs):
    dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    q, k, v = (t.to(dtype).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale,
                                         enable_gqa=q.shape[1] != k.shape[1])
    return out.transpose(1, 2).contiguous(), None              # flash-attention 3 returns (output, log-sum-exp)
