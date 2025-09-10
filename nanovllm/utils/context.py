from dataclasses import dataclass
import torch


"""
Context 作为数据类型的类，目的在于设置、保存一些全局变量，无需通过参数传递的方式传递
"""

@dataclass
class Context:
    # 当前是否为 prefill
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None

# 内置全局变量
_CONTEXT = Context()

# 在需要的时候通过 get_context 获取变量内容
def get_context():
    return _CONTEXT

# 在需要的时候，通过 set_context 设置变量内容
def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

# 在需要的时候，重置变量内容
def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
