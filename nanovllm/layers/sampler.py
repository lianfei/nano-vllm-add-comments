import torch
from torch import nn


class Sampler(nn.Module):
    def __init__(self):
        super().__init__()

    # 根据 logits [B * vocab_size] 和 temperatures [B] 进行 sample
    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # logits 结果除以 temperatures
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        # 按照 dim = -1 进行 softmax
        probs = torch.softmax(logits, dim=-1)
        # 得到 probs 除以一个随机数，获取最大值对应的 index, 为什么是 empty 待查询 TODO
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        # 返回概率最高的 index
        return sample_tokens