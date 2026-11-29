"""
Thin re-export of comfy.attention_sparse (= comfy_sparse_attn package, junctioned at load time).
"""
from comfy.attention_sparse import (  # noqa: F401
    scaled_dot_product_attention,
    sparse_scaled_dot_product_attention,
    dispatch_varlen_attention,
)

import torch
if torch.xpu.is_available():
    from ..xpu_backend import dense_attention as scaled_dot_product_attention
    from ..xpu_backend import sparse_attention as sparse_scaled_dot_product_attention
    from ..xpu_backend import varlen_attention as dispatch_varlen_attention
