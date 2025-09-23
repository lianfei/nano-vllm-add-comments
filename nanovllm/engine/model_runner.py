import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        # 从 config 中读取相应的信息，如: kvcache_block_size, enforce_eager, tensor_parallel_size 等
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        # nccl 是卡通信相关信息，设置通讯地址，端口2333，总的卡数 world_size, 当前卡 id=rank, 所有卡（ModelRunner 对象）都会设置
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        # 设置当前进程 torch 使用 device id 为 rank
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype() # float32
        # 设置 default 信息
        torch.set_default_dtype(hf_config.torch_dtype)
        # 设置之后的所有操作 torch 均从 cuda 分配
        torch.set_default_device("cuda")
        # 根据 hf_config 创建 Qwen3ForCausalLM 对象，模型在 cuda 上
        self.model = Qwen3ForCausalLM(hf_config)
        # 加载模型参数到模型对象中
        load_model(self.model, config.model)
        # 创建 Sampler 对象
        self.sampler = Sampler()
        # 模型预热过程
        self.warmup_model()
        # 分配 kv cache 过程，在 cuda 上分配
        self.allocate_kv_cache()
        # 如果没有开启 enforce_eager， 尝试进行 cuda graph 优化
        if not self.enforce_eager:
            self.capture_cudagraph()
        # 重置 CPU 和默认 type 信息，重置后续的操作在 CPU 上进行
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # 多卡情况下，相关的设置, dist.barrier() 设置进程栅栏，等待所有进程都到达此处，同时释放
        if self.world_size > 1:
            if rank == 0:
                # 当前为主进程，需要先创建共享内存，大小为 2**20， 名称为 nanovllm, 并分配
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                # 主线程完成分配后到达栅栏处等待其他进程到达栅栏处, 释放后完成对象创建，执行后续的操作
                dist.barrier()
            else:
                # 子进程进入后，首先在此等待主进程分配好共享内存，然后同时释放
                dist.barrier()
                # 获取主进程创建的名为 nanovllm 的共享内存，并保存下来
                self.shm = SharedMemory(name="nanovllm")
                # 完成共享内存获取后，进行 loop 循环，等待主进程发布执行的指令
                self.loop()

    def exit(self):
        if self.world_size > 1:
            # 退出时，关闭共享内存
            self.shm.close()
            # 设置栅栏，等待各进程同时到达
            dist.barrier()
            # 主进程释放共享内存的句柄
            if self.rank == 0:
                self.shm.unlink()
        # 释放 cuda graph 相关信息
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        # cuda 数据等待同步
        torch.cuda.synchronize()
        # 与 init_process_group 对应，销毁 process group
        dist.destroy_process_group()

    def loop(self):
        while True:
            # 死循环，从共享内存中读取执行的方法和对应的参数
            method_name, args = self.read_shm()
            # 执行命令
            self.call(method_name, *args)
            # 如果指令为 exit, 退出死循环
            if method_name == "exit":
                break

    def read_shm(self):
        # 此处涉及读取共享内存，必然是多卡执行，并且是子进程中的操作
        assert self.world_size > 1 and self.rank > 0
        # 等待主进程然后共享数据写入到共享内存，发送 event 信号
        self.event.wait()
        # 与写入匹配，先读取前 4 个字节，表示后续 buffer 的长度
        n = int.from_bytes(self.shm.buf[0:4], "little")
        # 根据 buffer 的内容，反序列化出方法名称和参数
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        # 清除 event 信号，否则上面的 wait 操作将不会等待
        self.event.clear()
        # 返回从共享内存中读取到的方法名称和参数
        return method_name, args

    def write_shm(self, method_name, *args):
        # 只有多卡执行，并且只有主进程才有写入共享内存的权利（发布执行指令），其他卡只有读取的权利（接收执行指令）
        assert self.world_size > 1 and self.rank == 0
        # 将方法名称+参数名称一起序列化
        data = pickle.dumps([method_name, *args])
        n = len(data)
        # 先写入数据的长度
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        # 再写入数据的内容
        self.shm.buf[4:n+4] = data
        # 给其他所有子进程发送 event 信号，告诉它们可以读取共享内存数据了
        for event in self.event:
            event.set()

    # 主要在 llm_engine.step 函数中调用 run 函数
    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            # 多卡状态下，在主进程中写入指令+参数到共享内存中，通知子进程获取数据，执行指令
            self.write_shm(method_name, *args)
        # 所有进程获取到指令+参数（主进程是传入的，子进程是从 shm 中读取到，loop 中执行 call 的，最终还是到这个地方执行）
        method = getattr(self, method_name, None)
        # 执行 method 方法，指定参数 args
        return method(*args)

    def warmup_model(self):
        # 清空没用的显存
        torch.cuda.empty_cache()
        # 重置用于跟踪给定设备的 Tensor 占用的最大GPU内存的起点
        torch.cuda.reset_peak_memory_stats()
        # 获取当前多 batch 最多使用 token 数，和每个 seq 最多使用多少个 token，（16384，4096）
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        # 使用上述两个变量计算，在每个句子都跑满的情况下，最多可以跑多少个句子，并于当前系统设置的取 min
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        # 构建 num_seqs 个 seqs, 每个 seq 都有 max_model_len 个 token, token 值均为 0
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        # 把已有信息当作 prefill, 执行 run 操作一次，预热
        self.run(seqs, True)
        # 清空没用的显存
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        # 获取 config, 和 hf_config
        config = self.config
        hf_config = config.hf_config
        # total: 当前 gpu 的总显存，free 是当前剩余的总显存, 与当前进程无关
        free, total = torch.cuda.mem_get_info()
        # used： 当前已使用的显存
        used = total - free
        # peak, current 与当前进程相关， peak 是当前进程从 torch 操作开始，统计的显存占用的最大值，current 是当前进程使用的显存值
        # 使用 peak - current 可以简单计算动态运行中，大概所需要的显存值
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        # 因为 tp, 每个 GPU 只需要计算其中一部分 QKV
        # 总的 num_key_value_heads 会被分配到 world_size 张卡上，每张卡需要的是 (num_key_value_heads // world_size)
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        """
        2: 表示 k 和 v
        num_hidden_layers: 表示 attention 的总层数，比如 Qwen3-0.6B 是 28 层
        block_size: 是 page_attention 定义的一个 block 放多少个 token, 例如: 256
        num_kv_heads: 单张卡上需要存放的 kv head 数量
        head_dim: 是没个头对应的 hidden 层的维度
        itemsize: 是类型占用的字节数，如 fp8: 1, bf16: 2
        block_bytes: 单个 block 针对当前模型来说，会占用多少个字节
        """
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * hf_config.head_dim * hf_config.torch_dtype.itemsize
        # 总的显存的一定比例 - 当前已使用的显存 - (peak - current)[动态计算中，可能需要的显存消耗]
        # 剩余的数值，能够创建多少个 block
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        # 实际分配 num_kvcache_blocks 个 block 的对象的显存块, 计算出来是 1174
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, hf_config.head_dim)
        layer_id = 0
        for module in self.model.modules():
            # 只有 Attention 中才有 k_cache 和 v_cache, 共计 28 层
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id] # k_cache: [config.num_kvcache_blocks, 256, 8, 128] => [1174, 256, 8, 128]
                module.v_cache = self.kv_cache[1, layer_id] # v_cache: [config.num_kvcache_blocks, 256, 8, 128] => [1174, 256, 8, 128]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            seqlen = len(seq)
            input_ids.extend(seq[seq.num_cached_tokens:])
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                start = seq.block_table[i] * self.block_size
                if i != seq.num_blocks - 1:
                    end = start + self.block_size
                else:
                    end = start + seq.last_block_num_tokens
                slot_mapping.extend(list(range(start, end)))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]: # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    # 根据 seqs 准备 decode 过程, 将 slot_mapping, context_lens, block_tables 通过 CONTEXT 传递
    # 将 input_ids 和 position 直接返回
    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    # run
    # 收集所有 seq 的 temperature，作为 tensor 返回
    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    # llm_engine.step 处调用，此处为真正的执行大模型得到结果的过程，传入的 seqs 为计划处理的 seqs, is_prefill 表示当前是否为 prefill 过程
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """
        prepare 过程： 如果当前是 prefill 过程，调用 prepare_prefill 过程，否则调用 prepare_decode 过程
        此过程，主要是将 seqs 相关的参数整理成 tensor, 并将其放到 cuda 上，同时通过 context 保存所需的参数，而无需通过传参的方式传递
        """
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        # 采样只在主 rank 上做，不需要在其他 rank 上做
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        # 核心为根据 input_ids + position 进行 inference 过程，并计算 logits
        logits = self.run_model(input_ids, positions, is_prefill)
        # 根据返回 logits 通过 sample 进行采样，此处也在 rank 上做
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        # 重置 context, 为下一步做准备
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])   # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs]) # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )