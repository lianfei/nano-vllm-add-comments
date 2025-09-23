import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


"""
LLMEngine 类是 LLM Engine 主体功能
"""
class LLMEngine:
    def __init__(self, model, **kwargs):
        # 首先获取 Config 中有哪些对象
        config_fields = {field.name for field in fields(Config)}
        # 将传入的 kwargs 中，key 在 config_fileds 中的提取出来，组建 key => value, 过滤掉不需要的
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        # 将 model + 组建的新的 k => v 合并到一起构建新的并且有效的 Config 对象
        config = Config(model, **config_kwargs)
        # ps && events 用来做多节点、多卡的
        self.ps = []
        self.events = []
        # 获取 multiprocess 的 spawn process
        ctx = mp.get_context("spawn")
        # 此处从 1 开始创建 ModelRunner，皆作为在子线程中的执行
        for i in range(1, config.tensor_parallel_size):
            # 获取 ctx => event, 并根据 process 用于执行 ModelRunner
            # 创建 event 用于数据、信息同步，wait, set, clear
            event = ctx.Event()
            # 创建进行执行 ModelRunner 对象
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            # 创建与 ModelRunner 对象相关的进程对象
            process.start()
            # 缓存 process && event
            self.ps.append(process)
            self.events.append(event)
        # 此处创建 id = 0 的执行过程，为主线程创建的，通过此主线程 ModelRunner 对象管理其他子进程对象
        self.model_runner = ModelRunner(config, 0, self.events)
        # 根据模型地址中 / tokenizer_config.json 创建 Tokenizer 对象
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        # 获取到 eos id 保存到 config 中
        config.eos = self.tokenizer.eos_token_id
        print(config)
        """
Config(model='pretrained_models/Qwen3-0.6B', max_num_batched_tokens=16384, max_num_seqs=512, max_model_len=4096, gpu_memory_utilization=0.9, tensor_parallel_size=1, enforce_eager=False, hf_config=Qwen3Config {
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
  "layer_types": [
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention",
    "full_attention"
  ],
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
  "transformers_version": "4.55.2",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 151936
}
, eos=151645, kvcache_block_size=256, num_kvcache_blocks=1174)
        """
        # 根据 config 创建 scheduler 对象, 调度器
        self.scheduler = Scheduler(config)
        # 注册在推出时，执行 exit 函数
        atexit.register(self.exit)

    def exit(self):
        # 向所有 model_runner 所有子进程发送 exit 指令，并执行主进程 model_runner 的 exit 操作
        self.model_runner.call("exit")
        # 删除 model_runner 对象
        del self.model_runner
        # 等待所有 process 结束
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # 如果 prompt 是 str, 先将其通过 tokenize 进行编码，得到 prompt id
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        # 根据 prompt + sampling_params 创建 Sequence
        seq = Sequence(prompt, sampling_params)
        # 将 Sequence 添加到调度器中，即将其添加到 waiting 中
        self.scheduler.add(seq)

    # 真实执行过程
    # generate
    def step(self):
        # is_prefill 代表当前是 prefill 过程，还是 decode 过程，此二者为相对独立的过程
        # seqs 表示当前计划处理的 seqs, 处理包括两种，prefill / decode
        seqs, is_prefill = self.scheduler.schedule()
        # 调用 model_runner 的 run 函数，将 seqs + is_prefill 作为参数传递过去，并得到返回的 token
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 得到新的 token 之后，进行后处理
        self.scheduler.postprocess(seqs, token_ids)
        # 将所有达到完成状态的 seqs (seq_id, 所有 decode 出来的 tokens) 作为 outputs
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        # 如果是 prefill 过程，返回所有 seqs 生成的 tokens 数，否则返回 seqs 个数的相反数
        # 如果是正数，说明是 prefill 过程，需要计算才能得到 tokens 数，如果是负数，说明是 decode 过程，每个 seq 一次只产生一个 token, 过也能反应生成的新的 token 数
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        return outputs, num_tokens

    # 当前调度器是否 finished
    def is_finished(self):
        return self.scheduler.is_finished()

    # 大模型生成入口
    # interface
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 显示进度条的方式
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        # 如果 sampling params 不是 list, 复制多份，与 prompts 1-1 对应
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 逐个根据 prompts + sampling_params 创建 Sequence, 添加到调度器 Schedual 中
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        # 准备输出，吞吐量相关的计算
        outputs = {}
        prefill_throughput = decode_throughput = 0
        # 当前没有 finished
        while not self.is_finished():
            # 计算时间
            t = perf_counter()
            # 核心计算，执行一步任务
            output, num_tokens = self.step()
            # 更新进度条
            if use_tqdm:
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            # 将输出进行整理，并更新进度条
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()
        return outputs