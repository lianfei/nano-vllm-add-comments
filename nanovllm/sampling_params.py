from dataclasses import dataclass

# 采样时使用

@dataclass
class SamplingParams:
    # 设置温度为 1.0，具有较强的随机性和创造性
    # logits / temperature -> softmax -> probs, temperature 越高，probs 越均匀，采样越随机
    temperature: float = 1.0
    # 生成的最大 token 数量，默认设置为 64
    max_tokens: int = 64
    # 是否忽略结束标记（eos），默认设置为 False
    ignore_eos: bool = False

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"