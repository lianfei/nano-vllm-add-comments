import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


# Qwen3Attention
# num_head 与 num_kv_head 的区别是： num_head 是 query 的 head 数，num_kv_head 是 key && value 的 head 数
class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,                   # 1024
        num_heads: int,                     # 16
        num_kv_heads: int,                  # 8
        max_position: int = 4096 * 32,      # 40960
        head_dim: int | None = None,        # 128
        rms_norm_eps: float = 1e-06,        # 1e-06
        qkv_bias: bool = False,             # False
        rope_theta: float = 10000,          # 1000000
        rope_scaling: tuple | None = None,  # None
    ) -> None:
        super().__init__()
        # tp 相关操作，均与卡通信相关
        tp_size = dist.get_world_size()
        # 记录总的 head 数, 16
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        # 计算每张卡分到的 head 数, 16 / tp
        self.num_heads = self.total_num_heads // tp_size
        # 8
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        # 计算每张卡分到的 kv_head 数, 8 / tp
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        # 如果给了 head_dim 直接使用，没有给，通过 hidden_size 与总 head 数进行计算, 128
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        # query 是 num_head 个 head_dim， 总的大小, 16 / tp * 128 = 2048 / tp
        self.q_size = self.num_heads * self.head_dim
        # key 和 value 的 size 是一致的，为 num_kv_heads 个 head_dim, 总的大小, 8 / tp * 128 = 1024 / tp
        self.kv_size = self.num_kv_heads * self.head_dim
        # scaling 大小为 1 / sqrt(D), 0.08838834764831845
        self.scaling = self.head_dim ** -0.5

        # q,k,v 的 weight 已经打包在一起，所以此处只是一次推理
        self.qkv_proj = QKVParallelLinear(
            hidden_size,                # 1024
            self.head_dim,              # 128
            self.total_num_heads,       # 16
            self.total_num_kv_heads,    # 8
            bias=qkv_bias,              # False
        )
        # 计算 output 的推理
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,   # 2048
            hidden_size,                            # 1024
            bias=False,
        )
        # 旋转 embedding 矩阵，position
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        # 真正计算 Attention 的过程
        self.attn = Attention(
            self.num_heads,     # 16 / tp
            self.head_dim,      # 128
            self.scaling,
            self.num_kv_heads,  # 8 / tp
        )
        # query 和 key 需要进行 norm 之后在计算
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # 一次推理，得到 qkv
        qkv = self.qkv_proj(hidden_states)
        # 分拆 qkv => q, k, v
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # q, k 进行 norm
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim))
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim))
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        # 计算 q, k 的旋转 embedding
        q, k = self.rotary_emb(positions, q, k)
        # 计算真正的 attention
        o = self.attn(q, k, v)
        # 得到的结果进行 projection, 对外输出
        output = self.o_proj(o.flatten(1, -1))
        return output


# MLP: 多层感知机
"""
Qwen3MLP 包含 3 个模块，需要注意的是上采样、下采样都是 Parallel 操作
    gate_up_proj: MergedColumnParallelLinear (Linear), 一种上采样机制
    down_proj: RowParallelLinear, 一种下采样知己
    act_fn: SiluAndMul, 激活函数
[x] => <gate_up_proj> => [gate_up] => <act_fn> => [x] => <down_proj> => [x]
"""
class Qwen3MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    # 先上采样，再激活，在下采样
    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


# Qwen3Model 的核心网络结构， N x Qwen3DecoderLayer
"""
Qwen3DecoderLayer 包含 4 个模块
    self_attn: Qwen3Attention, 核心计算 Attention 模块
    input_layernorm: RMSNorm, 将输入的 hidden_states 进行 norm
    post_attention_layernorm: RMSNorm, 将 attention 的输出进行 norm，之后将被送入 mlp
    mlp: Qwen3MLP, 得到最终的结果，对外输出
"""
class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        # SelfAttention 对象
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,                     # 1024
            num_heads=config.num_attention_heads,               # 16
            num_kv_heads=config.num_key_value_heads,            # 8
            max_position=config.max_position_embeddings,        # 40960
            rms_norm_eps=config.rms_norm_eps,                   # 1e-06
            qkv_bias=getattr(config, 'attention_bias', False),  # False
            head_dim=getattr(config, 'head_dim', None),         # 128
            rope_theta=getattr(config, "rope_theta", 1000000),  # 1000000
            rope_scaling=getattr(config, "rope_scaling", None), # None
        )
        # MLP 对象
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,                     # 1024
            intermediate_size=config.intermediate_size,         # 3072
            hidden_act=config.hidden_act,                       # silu
        )
        # RMSNorm 对象，输入的信息在处理前需要先 Norm
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # RMSNorm 对象，attention 的结果需要 Norm 之后，再送给多层感知机（MLP）网络
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 对输入进行正则，如果 residual 为 None, 只使用 hidden_states, 否则使用 hidden_states 和 residual 进行计算
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        # 将 hidden_states 与 position 信息传入 self_attn 模块计算
        hidden_states = self.self_attn(positions, hidden_states)
        # attention 的结果需要进行 norm
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        # 之后送入 mlp 得到最终返回的 hidden_states
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


"""
Qwen3Model 包含 3 个部分
    embed_tokens: VocabParallelEmbedding, 将输入的 input tensor (int? id) 转换成 embedding
    layers: list of Qwen3DecoderLayer, 核心 transformer 结构
    norm: RMSNorm, 得到的结果需要进行 norm 之后输出
[input_ids] => <embed_tokens> => [hidden_states] + [positions] => N x <layers> => [hidden_states] + [positions] => <norm> => [hidden_states]
"""
class Qwen3Model(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        # vocab_size: 151936, hidden_size: 1024
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        # num_hidden_layers: 28
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        # RMS: 算术均方根正则，1、计算所有元素的算术平方根 2、逐个元素 / 算术平方根
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # 首先将输入的 input tensor 转换成 embedding
        hidden_states = self.embed_tokens(input_ids)
        # residule 初始状态为 None
        residual = None
        # 将 position, hidden_states, residule 循环送入 layer 中计算更新 hidden_states, residual
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        # 最终结果进行 RMSNorm 输出
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


"""
Qwen3ForCausalLM 包含 2 个模块
    model: Qwen3Model, 用于模型核心推理过程，得到结果用于计算 logits
    lm_head: ParallelLMHead, 用于计算 logits, 得到的结果用于 sample
"""
class Qwen3ForCausalLM(nn.Module):
    # 模型加载时需要，文件中的名称、模型中的名称对应映射、替换关系，一般针对于打包时，模型进行压缩、拼接的场景
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        # 主要包括 2 层，1 - Qwen3Model, 2 - ParallelLMHead
        # 根据 config 信息，创建 Qwen3Model 对象，核心模型推理模块
        self.model = Qwen3Model(config)
        # 根据 vocab_size 和 hidden_size 信息，创建 ParallelLMHead 对象，根据 hidden 数据，计算 logits
        # vocab_size: 151936, hidden_size: 1024
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings: # true
            self.lm_head.weight.data = self.model.embed_tokens.weight.data
        print("=" * 50)
        print(f"Qwen3Model is: \n{self.model}\n")
        print(f"ParallelLMHead is: \n{self.lm_head}\n")
        print("=" * 50)
        """
Qwen3Model is: 
Qwen3Model(
  (embed_tokens): VocabParallelEmbedding()
  (layers): ModuleList(
    (0-27): 28 x Qwen3DecoderLayer(
      (self_attn): Qwen3Attention(
        (qkv_proj): QKVParallelLinear()
        (o_proj): RowParallelLinear()
        (rotary_emb): RotaryEmbedding()
        (attn): Attention()
        (q_norm): RMSNorm()
        (k_norm): RMSNorm()
      )
      (mlp): Qwen3MLP(
        (gate_up_proj): MergedColumnParallelLinear()
        (down_proj): RowParallelLinear()
        (act_fn): SiluAndMul()
      )
      (input_layernorm): RMSNorm()
      (post_attention_layernorm): RMSNorm()
    )
  )
  (norm): RMSNorm()
)

ParallelLMHead is: 
ParallelLMHead()
        """

    # 模型核心推理模块，主要是调用 Qwen3Model 推理
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)
    
    # 根据 Qwen3Model 的结果计算 logits, 将被用来 sample
    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)
    
