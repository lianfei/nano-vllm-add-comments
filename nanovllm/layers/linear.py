import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator


"""
LinearBase 中虽然记录了 tp_rank 和 tp_size 变量，但是加载 weight 部分并没有根据 size 及 tp 参数，对 weight 进行拆分
故此处应该是不支持多 devices 的, Parallel 不 OK
"""
class LinearBase(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        # 数据存储，按照列优先的方式存储, 注意此处的 weight 是列优先存储，计算的时候会进行转置
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


# 简单粗暴的 linear 替代
class ReplicatedLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 直接 cp 参数
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x * weight^T + bias
        return F.linear(x, self.weight, self.bias)
    

"""
此处重载构造函数中的 output_size 根据 tp_size 进行变化，实际上，此处分配的空间是子空间
weight_loader 过程中，因为 param_data 的维度已经是子空间维度，故 start_idx 和 shard_size 能够对应子空间，故加载的参数为子空间数据
！！！Parallel OK！！！
"""
class ColumnParallelLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 注意，此处 param 是在当前 devices 上的一个“片“，对应的 output_size 已经除以 tp_size
        # 如加载的全量数据为 128 x 256, 真实的数据存储为转置的，即， 256 x 128
        # 平分到 4 张卡上，此处为 ”ColumnParallel“, 会将第 0 维（output_size）拆分成 4 分，起始：[0, 64, 128, 192] x 128
        # 第 1-st 卡存储的是 [64: 64+64, 128] 的数据
        # 当输入为 2 x 128, 与之计算时， F.linear(x, self.weight, self.bias), 会将 weight 转置为 128 x 64
        # 最终的计算过程为 (2 x 128) x (128 x 64) => (2 x 64)
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 此处 tp 是列并行计算，weight 已经处理完毕，x 不需要拆分，故直接计算即可
        # 同时计算的结果不是直接输出，会送入后续进行进一步计算，计算结果也不需要 reduce
        return F.linear(x, self.weight, self.bias)
    

class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    """
    此处以 input_size = 1024, output_sizes = [3072, 3072]， 需要放到 4 张卡上为例, 列并行，相当于对 output 进行拆分
    param 为分配到当前卡上的 weight 对象，sum(output_sizes) = 6144, 在 ColumnParallelLinear 中被拆分到 4 张卡上，故 param 的 weight 保存为（经过转置） 1536 x 1024
    loaded_weight: 分别为 0-gate,1-up, 大小均为（经过转置后）3072 x 1024， 以 1-st 卡为例
    【gate】 针对 1-st 卡，loaded_shard_id = 0， sum(self.output_sizes[:loaded_shard_id]) = 0， 故 shard_offset = 0, self.output_sizes[loaded_shard_id] = 3072, 所以 shard_size = 3072 / 4 = 768, 得到的 param_data 对象为 param 中的 [:768, 1024] 部分，同时 loaded_weight 是将原始 loaded_weight: 3072 x 1024 按照维度 0，评分为 4 分，并获取 tp_rank = 1 部分，[768:1536, 1024], 大小为 768 x 1024, 数据加载到 param_data 中
    【up】 针对 1-st 卡，大致思路是一样的，区别在于 loaded_shard_id = 1，sum(self.output_sizes[:loaded_shard_id]) / 4 = 768, 故 shard_offset = 768, self.output_sizes[loaded_shard_id] = 3072, 所以 shard_size = 3072 / 4 = 768, 得到的 param_data 对象为 param 中的 [768:1536, 1024] 部分, 同时 loaded_weight 是将原始 loaded_weight: 3072 x 1024 按照维度 0，评分为 4 分，并获取 tp_rank = 1 部分，[768:1536, 1024], 大小为 768 x 1024, 数据加载到 param_data 中
    【forward】直接复用 ColumnParallelLinear 的
    """
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)

    
class QKVParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        hidden_size: int,                       # 1024
        head_size: int,                         # 128
        total_num_heads: int,                   # 16
        total_num_kv_heads: int | None = None,  # 8
        bias: bool = False,                     # False
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        # 计算每个 device 可以分到的 head 数，主要是 q 的 head
        self.num_heads = divide(total_num_heads, tp_size)
        # 计算每个 device 可以分到的 k, v head 数
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        # 计算总的输出大小，在 Parallel 操作中被 devide, (16 + 2 * 8) * 128 = 32 * 128 = 4096
        # 分到每张卡上的大小均为 q:k:v = 16:8:8
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            # 加载 q 部分weight 到当前 device, 对应一张卡的大小应该是 num_heads * head_size, offset 为 0 
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            # 加载 k 部分 weight 到当前 device, 对应一张卡的大小应该是 num_kv_heads * head_size, offset 为 q 加载后的偏移量，num_heads * head_size
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            # 加载 v 部分的 weight 到当前 device, 对应一张卡的大小应该是 num_kv_heads * head_size, offset 为 q + k 加载后的偏移量，num_heads * head_size + num_kv_heads * head_size
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        # 从当前 param 数据块中取出对应的部分 [shard_offset:shard_offset+shard_size, :]
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # 将加载的 weight 按照 tp_dim 拆分成 tp_size 份，取其中的第 tp_rank 份，大小应该也是 [shard_offset:shard_offset+shard_size, :]
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        # 将获取到的权重 cp 到当前对象的 weights 对应位置
        param_data.copy_(loaded_weight)


"""
此处重载构造函数中的 input_size 根据 tp_size 进行变化，实际上，此处分配的空间是子空间
weight_loader 过程中，因为 param_data 的维度已经是子空间维度，故 start_idx 和 shard_size 能够对应子空间，故加载的参数为子空间数据
！！！Parallel OK！！！
"""
class RowParallelLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 注意，此处 param 是在当前 devices 上的一个“片“，对应的 input_size 已经除以 tp_size
        # 如加载的全量数据为 128 x 256, 真实的数据存储为转置的，即， 256 x 128
        # 平分到 4 张卡上，此处为 ”RowParallel“, 会将第 1 维（input_size）拆分成 4 分，起始：256 x [0, 32, 64, 96]
        # 第 1-st 卡存储的是 [256, 32:32+32] 的数据
        # 当输入为 2 x 128, 分到当前卡的大小为 2 x 32 与之计算时， F.linear(x, self.weight, self.bias), 会将 weight 转置为 32 x 256
        # 最终的计算过程为 (2 x 32) x (32 x 256) => (2 x 256)
        # 最终所有的卡上计算出来的结果加起来 => (2 x 256)
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 注意 bias 只放在 device-0 上，其他没有
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            # 最终将所有卡上的结果加起来，all_reduce 默认操作位 SUM
            dist.all_reduce(y)
        return y