"""Causal Flash SDPA for unpadded, full-sequence Qwen training only."""
import torch
from transformers.utils import import_utils
import_utils._torchvision_available=False
from transformers.models.qwen3 import modeling_qwen3
from transformers.integrations import sdpa_attention


def causal_mask_is_implicit(**kwargs):
    # The experiment never supplies padding, sliding windows, or a KV cache.
    # sdpa_attention_forward sets is_causal=True for these full-sequence inputs.
    return None


def repeat_kv_explicitly(attention_mask, key):
    return False


modeling_qwen3.create_causal_mask=causal_mask_is_implicit
sdpa_attention.use_gqa_in_sdpa=repeat_kv_explicitly
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(False)
