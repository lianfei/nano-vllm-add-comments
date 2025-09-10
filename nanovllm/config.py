import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    # 预训练模型的路径
    model: str
    # 最大多 batch 推理 tokens 的总数量
    max_num_batched_tokens: int = 16384
    # 最大可处理的 Sequences(Request 等价)数量
    max_num_seqs: int = 512
    # 模型可以处理的最大 Sequence 长度
    max_model_len: int = 4096
    # GPU 预计使用的显存比例，KV Cache 大小 = 总显存 * gpu_memory_utilization - 模型本身占用的显存 - 其他开销
    gpu_memory_utilization: float = 0.9
    # 张量并行的大小，默认为 1，表示不使用张量并行，最大支持 8，表示计算放到多少个 GPU 上
    tensor_parallel_size: int = 1
    # 是否强制使用 eager 模型，开启表示关闭 cuda graph, 表示立即执行，不会优化图
    enforce_eager: bool = False
    # 保存一些 hf 的配置信息
    hf_config: AutoConfig | None = None
    # 结束标记，默认为 -1，表示不设置
    eos: int = -1
    # KV Cache 每个 block 的大小，默认为 256，表示每个 block 包含 256 个 token
    kvcache_block_size: int = 256
    # 能够创建的 kvcache blocks 的最大数量，默认为 -1，表示根据显存自动计算
    num_kvcache_blocks: int = -1

    # 完成初始化后，调用
    def __post_init__(self):
        # model 参数必须是一个目录
        assert os.path.isdir(self.model)
        # 每个 block 的大小必须是 256 的倍数
        assert self.kvcache_block_size % 256 == 0
        # 张量并行计算的大小必须是 1 到 8 之间
        assert 1 <= self.tensor_parallel_size <= 8
        # 读取 hf 的配置信息
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 计算单个 Sequence 处理的 token 的最大值
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        # 多 batch 图例的最大 tokens 数必须大于模型能够处理的单个的最大长度
        assert self.max_num_batched_tokens >= self.max_model_len

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="read config")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the pretrained model",
    )        
    args = parser.parse_args()
    config = Config(model=args.model)
    print(config)


"""
pretrained_models/Qwen3-0.6B/config.json
{
  "architectures": [
    "Qwen3ForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 1024,
  "initializer_range": 0.02,
  "intermediate_size": 3072,
  "max_position_embeddings": 40960,
  "max_window_layers": 28,
  "model_type": "qwen3",
  "num_attention_heads": 16,
  "num_hidden_layers": 28,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_scaling": null,
  "rope_theta": 1000000,
  "sliding_window": null,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.0",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 151936
}
"""