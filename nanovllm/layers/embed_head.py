import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


# VocabParallelEmbedding 主要实现 Embedding 功能
class VocabParallelEmbedding(nn.Module):
    # num_embeddings: 151936
    # embedding_dim: 1024
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        # 获取当前 devices id
        self.tp_rank = dist.get_rank()
        # 获取总的 devices 数量
        self.tp_size = dist.get_world_size()
        # vocab size 必须能被卡数整除，保证每张卡能分配到相同大小的段
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        # weight 被切分成 tp_size, 每一片的大小, 例： vocab_size = 151936, tp_size = 8, 此处 num_embeddings_per_partition = 151936 / 8 = 18992
        # 如果 embedding_dim = 1024, 加载的 weight 为 151936 x 1024, 每个片为 18992 x 1024
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        # 第 i 的片段，存储的 weight 是 [i * num_embeddings_per_partition : (i + 1) * num_embeddings_per_partition]
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        # 分配当前片段存储所需空间
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        # 按照第 0 个维度，从 start_idx 开始，获取 shared_size 大小的 weight
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        # 将获取的片段数据保存到 param 中
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            # 当前只会处理 id 在 vocab_start_idx -> vocab_end_idx 的数据，需要将非此段 id 的数据全部置为 0
            # 1、 找出所有在此范围内的 id index， mask 对应位置为 1， 其他为 0
            # 2、 当前 weight 获取时，数组操作得从 0 开始，故 id - start_idx 即可
            # 3、 mask 作用到 2 的结果，即可将所需的 id 保存，其他全部置为 0
            # 例，当前 id 为 [8, 5, 3, 1], vocab_size 为 10，2 个片段分别为 [0:5, :] 和 [5:10, :]
            # 对应两张卡的 mask 为 [0, 0, 1, 1] 和 [1, 1, 0, 0]
            # 修改后的 x 为 [0, 0, 3, 1] 和 [8, 5, 0, 0], 分别在不同的卡上取 embedding
            # 最终的结果再相加
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y
            # 收集多张卡的结果，默认操作位 SUM, 得到最终的结果
            dist.all_reduce(y)
        return y    


class ParallelLMHead(VocabParallelEmbedding):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        # num_embeddings: 151936, embedding_dim: 1024
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        """
        x 为 B * Seq * dim
        weight 全局位 vocab_size * dim, 当前片段为 num_embeddings_per_partition * dim
        F.linear(x , self.weight) 为 x * weight^T， 最终的维度为 B * Seq * num_embeddings_per_partition
        每张卡计算后，会产生 N 个 （B * Seq * num_embeddings_per_partition）结果，其中 N * num_embeddings_per_partition = vocab_size, 在按照 dim = -1, 进行 cat, 得到 B * Seq * vocab_size
        """
        logits = F.linear(x, self.weight)
        if self.tp_size > 1:
            # 在 0 号卡上分配 tp_size 个 logits,
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            # 把所有的 logits 结果组合起来，存放到 0 号卡，保存到 all_logits 中
            dist.gather(logits, all_logits, 0)
            # 在 0 号卡上，按照最后一个维度拼接在一起，得到总的 logits
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits