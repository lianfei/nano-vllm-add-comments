import torch
from torch import nn
import torch.nn.functional as F

# SiluAndMul 激活函数
class SiluAndMul(nn.Module):
    def __init__(self):
        super().__init__()

    # 输入的 x 是拼接的数组，首先按照最后一个维度拆分成 2 个，如 x = B x 2N => x1 = B x N, x2 = B x N
    # 然后计算 silu(x1) * x2
    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return F.silu(x1) * x2
