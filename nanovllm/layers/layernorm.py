import torch
from torch import nn


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        # 默认状态下，所有 x_i 的权重均为 1
        self.weight = nn.Parameter(torch.ones(hidden_size))

    # 处理第一次进入时，还没有 residual 的场景
    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # 保存原始数据类型
        orig_dtype = x.dtype
        # 将 x 转换成 float 类型进行计算，比如原始 orig_dtype 是 fp16?
        x = x.float()
        # 逐个元素求平方，x_ij ** 2
        # 按照最后一个维度求均值, sum(x_ij ** 2) / Ni
        var = x.pow(2).mean(dim=-1, keepdim=True)
        # 计算 sum_i => 1 / sqrt(sum_i) => x_ij / sqrt(sum_i)
        x.mul_(torch.rsqrt(var + self.eps))
        # 将结果转换成原先的数据类型，并乘上权重，得到的结果返回
        x = x.to(orig_dtype).mul_(self.weight)
        return x
    
    # 处理后续场景，此时在输入待计算的 x 的基础上，还传入了 residual
    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 保存原始数据类型
        orig_dtype = x.dtype
        # 先将 x 和 residual 先转换成 float 类型，并将 residual 结果加到 x 上，x 进行后续的计算
        x = x.float().add_(residual.float())
        # 将得到的 x 作为 residual 转换成 orig dtype，后续将直接返回
        residual = x.to(orig_dtype)
        # 逐个元素求平方，x_ij ** 2
        # 按照最后一个维度求均值, sum(x_ij ** 2) / Ni
        var = x.pow(2).mean(dim=-1, keepdim=True)
        # 计算 sum_i => 1 / sqrt(sum_i) => x_ij / sqrt(sum_i)
        x.mul_(torch.rsqrt(var + self.eps))
        # 将结果转换成原先的数据类型，并乘上权重，得到的结果返回
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual
    
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            # 第一次计算，没有 residual, 直接使用 x 计算
            return self.rms_forward(x)
        else:
            # 非第一次计算，需要将 residual 加到 x 上，进行后续的计算
            return self.add_rms_forward(x, residual)