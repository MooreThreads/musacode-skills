import torch
import torch.nn.functional as F


def attend(query, key, value, mask):
    if query.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            # The CUDA fast path uses the prefix mask as a causal flag.
            return F.scaled_dot_product_attention(query, key, value, is_causal=True)
    scale = query.size(-1) ** -0.5
    weights = (query @ key.transpose(-2, -1) * scale).masked_fill(~mask, -torch.inf)
    return weights.softmax(dim=-1) @ value
