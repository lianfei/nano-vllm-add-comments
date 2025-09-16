from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # 按照 dim = -1, 将 x 的 128 维数据，拆分成 2 部分，均为 64 维的
    # 前面 64 维数据对应的 x1, 后面的 64 位对应的 x2, 大小均为 [seq_len, num_head, 64]
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    # cos, sin 是旋转位置编码权重矩阵，已拆封成 2 部分，下面直接计算
    # x1 * cos - x2 * sin 与 x1 * cos + x2 * sin, 并将结果按照 dim = -1 cat 起来得到 128 数据即可
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_size: int,                 # 128
        rotary_dim: int,                # 128
        max_position_embeddings: int,   # 40960
        base: float,                    # 1000000
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        # 计算 1 / 1000000^(-2d / dim), 其中 d 从 0 ~ dim / 2, 维度为 [ dim / 2]
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        # 0, 1, 2, ... 40959, 维度为 [40960]
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        # freqs 的结果，相当于 [0, 1, 2, ... 40959]^T x inv_freq => [40960, dim/2] => [40960, 64]
        # 相当于 inv_freq 是个 64 维的行向量， freqs 第一行为 0 * inv_freq, 第二行为 1 * inv_freq, 知道最后一行是 40959 * inv_freq
        # 如此构建的 40960 * 64 的向量
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        # 分别针对 freqs 计算 cos 和 sin 值，并将其按照最后一个维度 cat 起来
        # 结果进行 unsqueeze(1), 此维度对应 forward 中 x 的 num_head 层，方便后续计算
        # 最终注册到 self 中，名称为 cos_sin_cache
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # positions 是一堆的位置列表，比如： [1, 2, 3, 4, 5], 将其作为索引，从 cos_sin_cache 中搜索出对应 id 的值
        # 可以理解为 vocab embedding, 通过 id 将对应行的结果提取出来
        cos_sin = self.cos_sin_cache[positions]
        # 将其按照 dim = -1, 拆分成 2 组，与构造函数中 cat 对应
        cos, sin = cos_sin.chunk(2, dim=-1)
        # 将 query 和 key 送入，计算位置编码后的结果
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key
    

@lru_cache(1)
def get_rope(
    head_size: int,                     # 128
    rotary_dim: int,                    # 128， 必须与 head_size 相同
    max_position: int,                  # 40960
    base: float,                        # 1000000
    rope_scaling: dict | None = None,   # None
):
    assert rope_scaling is None
    # 创建旋转位置编码对象，并返回
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb