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
            # 根据不同的 batch size 创建不同的 graph, 主要针对 decode 过程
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

    """
    根据 Sequence 列表中所有的 seq 创建 block_tables tensor
    """
    def prepare_block_tables(self, seqs: list[Sequence]):
        # 首先找到所有 Seq 中需要的 block_table 的最大长度
        max_len = max(len(seq.block_table) for seq in seqs)
        # 将所有 seq 的 block_table 填充到 max_len, 填充的数据为 -1
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        # 构建 block_tables tensor, 并推送到 cuda 上
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 返回 block tables tensor
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        # 用于存储当前输入 id
        input_ids = []
        # 用于存储每个输入 id 在对应 seq 中的 id 信息
        positions = []
        # 用于存储非 cache 的 token 的累加长度，当前 seq 的非 cache token 长度 = 后一个值 - 前一个值
        cu_seqlens_q = [0]
        # 用于存储所有 token 的累加长度，当前 seq 的长度 = 后一个值 - 前一个值
        cu_seqlens_k = [0]
        # 当前所有 seq 中非 cache 的 token 长度的最大值
        max_seqlen_q = 0
        # 当前所有 seq 中的 token 长度的最大值
        max_seqlen_k = 0
        """
        创建 LLM_Engine 对象时，先创建 ModelRunner 对象，再创建 Scheduler 对象
        在创建 ModelRunner 对象时，会调用 allocate_kv_cache 函数，将剩余（计算得到）的显存按照 num_layer, num_head 等信息分配成对象，此时会根据 head 情况，计算得到 num_kvcache_blocks
        接着创建 Schedule 对象时，会根据 num_kvcache_blocks 和 kvcache_block_size 创建 blockmanager 对象，此对象作为 kv_cache 的 block 级别的 index, 例如 kvcache 中分配的为 100 个对象，block_size 为 4，共计创建 25 个 block, 如此与 100 个 kvcache 对象 1-1 对应
        kvcache[0:4] 对应 block[0] 中的 4 个对象
        kvcache[4:8] 对应 block[1] 中的 4 个对象
        kvcache[8:12] 对应 block[2] 中的 4 个对象
        ...
        kvcache[96:100] 对应 block[24] 中的 4 个对象
        通过 block_id 和 offset 就可以找到 kvcache 中的索引，比如 block_id = 3, offset = 2, 对应 kvcache 的 id = 3 * 4 + (2 - 1) = 13, 反过来 kvcache id 为 13，13 / 4 = 3, 余数为 13 - 3 * 4 = 1， 所以 offset = 2
        NOTE: 这里有个问题是，多卡情况下，如果每张卡的显存大小不一致，计算出来的 num_kvcache_blocks 也不一样，如此计算的 block_manager 对象大小可能不正确，这里的 num_kvcache_blocks 只根据【主进程对应的卡】显存余额对应计算的
        """
        slot_mapping = []
        block_tables = None
        # 针对 seqs 中的所有 seq 进行循环
        for seq in seqs:
            # 获取当前 seq 的长度
            seqlen = len(seq)
            # 将 seq 中的非 cache input id 放到 input_ids 中，注意此处为一维数组，而非 B*SEQ_LEN 的二维数组
            input_ids.extend(seq[seq.num_cached_tokens:])
            # 记录当前 seq 中非 cache 的 token 对应的 position 信息，注意从这里可以看出，此处假定从某个 block 为非 cache 开始，后面的都不会是 cache 的
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            # 记录当前 seq 中有多少个非 cache token
            seqlen_q = seqlen - seq.num_cached_tokens
            # 记录当前 seq 中有多少个 token
            seqlen_k = seqlen
            # 保存截止当前 seq 非 cache 的 token 总数
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            # 保存截止当前 seq 所有 token 的总数
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            # 记录当前所有 seq 中非 cache 的token 数的最大值
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            # 记录当前所有 seq 中 toekn 的最大值
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            # 如果当前 seq 没有分配好 block 对象，比如 warmup 阶段
            if not seq.block_table:    # warmup
                continue
            # 根据非 cache token 存储的 block，尝试分配 slot 对象，用于存储 kv cache
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                # 当前非 cache block 对应于 kvcache 的起始位置 id
                start = seq.block_table[i] * self.block_size
                # 如果当前非 seq 的最后一个 block，说明该 block 肯定是被填充满的，end 位置的 offset = block_size
                if i != seq.num_blocks - 1:
                    end = start + self.block_size
                else:
                    # 如果当前是 seq 的最后一个 block, 说明该 block 有可能没有被填充满，end 位置的 offset 即为最后一个 block 对应的 token 位置，注意从 0 开始
                    end = start + seq.last_block_num_tokens
                # 当前为 prefill 阶段，每个非 cache 的 token 均需要一个 kvcache 节点，所以将 start:end 全部放到 slot_mapping 中
                slot_mapping.extend(list(range(start, end)))
        # 如果存在 cache 的 token, 导致 cu_seqlens_k[-1] 与 cu_seqlens_q[-1] 不一样，重组 block_tables
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]: # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        # 将 input_ids 转换成 tensor, 并推送到 cuda 上
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 将 positions 转换成 tensor, 并推送到 cuda 上
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 将 cu_seqlens_q 转换成 tensor, 并推送到 cuda 上
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 将 cu_seqlens_k 转换成 tensor, 并推送到 cuda 上
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 将 slot_mapping 转换成 tensor, 并推送到 cuda 上
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        """
        is_prefill: 设置为 True，表明当前为 prefill 过程
        cu_seqlens_q: 设置为当前的 cu_seqlens_q
        cu_seqlens_k: 设置为当前的 cu_seqlens_k
        max_seqlen_q: 设置为当前的 max_seqlen_q
        max_seqlen_k: 设置为当前的 max_seqlen_k
        slot_mapping: 设置为当前的 slot_mapping
        context_lens=None
        block_tables: 设置为当前的 block_tables
        """
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    # 根据 seqs 准备 decode 过程, 将 slot_mapping, context_lens, block_tables 通过 CONTEXT 传递
    # 将 input_ids 和 position 直接返回
    # 此时已经经过了 prefill 过程，每次只需要最后一个 token 用于计算下一个 token
    def prepare_decode(self, seqs: list[Sequence]):
        # 用于记录输入 id
        input_ids = []
        # 用于记录每个输入的 position 信息
        positions = []
        # 用于存储当前 k,v cache, 保存 id 信息
        slot_mapping = []
        # 用于存储每个 seq 的长度
        context_lens = []
        # 针对 seqs 中的每个 seq 循环
        for seq in seqs:
            # 首先将 seq 的最后一个 token 放到 input_ids 中，用于计算下一个 token, 注意此处不是二维数组，而是将其拼接在一起，构建一维数组
            input_ids.append(seq.last_token)
            # 记录 seq 最后一个 token 在对应的 seq 中的位置，用于计算 position embedding
            positions.append(len(seq) - 1)
            # 记录 seq 的长度
            context_lens.append(len(seq))
            """
            此处的过程大致如下：
            1、根据输入计算得到 q,k,v, 并将 k,v 保存到 cache 中
            2、计算 attention, 并通过 sample 获得下一个 token
            3、将新创建的 token 追交到 seq 中，此时 num_token 已经自增
            4、此处需要准备一个 slot 用于存储下一个 k、v, 需要取 last_block_num_tokens - 1
            举例如下：当前 prefill 中有 10 个 token, block_size 为 4, 此时已经存储满了 0、1 两个 block, 并分配了 2 号 block
            1、计算 q,k,v, 并将 k, v 保存到 cache 中
            2、计算 attention 之后，通过 sample 得到第 11 个 token
            3、将第 11 个 token 追加到 seq 中，此时 num_token = 11
            4、block_table[-1] 存储这最后一个 block 对应的 id, 将其与 block_size 相乘得到该 block 的起始位置 id (从 0 开始)
            5、self.num_tokens - (self.num_blocks - 1) * self.block_size = 11 - （3 - 1） * 4 = 3 = last_block_num_tokens
            6、此时已经使用的 k,v 的 id 为 9 (第 10 个)，下一个待获取的是 id = 10 (第 11 个)，对应到最后一个 block 的 id 是 3 - 1 = 2
            所以此处将对应于 block_table[-1] 的 block, 第 seq.last_block_num_tokens - 1 取出来放在 slot 中，用于存储下一次的 k,v
            此处需要强调的是，先存储 k,v，在 sample 新的 token, 是的 num_token 自增，序号需要 -1
            """
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        # 将 input_ids 转换成 tensor, 并推送到 cuda 上
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 将 positions 转换成 tensor, 并推送到 cuda 上
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 将 slot_mapping 转换成 tensor, 并推送到 cuda 上
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 将 context_lens 转换成 tensor, 并推送到 cuda 上
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 准备 block_table
        block_tables = self.prepare_block_tables(seqs)
        """
        设置 context, 总共有以下信息:
        is_prefill: 设置为 False, 表示当前非 prefill 过程
        cu_seqlens_q=None
        cu_seqlens_k=None
        max_seqlen_q=0
        max_seqlen_k=0
        slot_mapping: 设置为当前 slot_mapping
        context_lens: 设置为当前 context_lens
        block_tables: 设置为当前 block_tables
        """
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    # run
    # 收集所有 seq 的 temperature，作为 tensor 返回
    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        for seq in seqs:
            # 获取每个 seq 的 temperature
            temperatures.append(seq.temperature)
        # 构建 tensor, 并推送到 cuda 上
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        # 返回 temperatures tensor 对象
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # prefill 过程，或者开启 enforce_eager(不开启 CUDA Graph 模式) 或者 batch size > 512 (CUDA Graph 缓存的最大 bs 为 512)，直接执行 model => 计算 logits
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # 首先执行 model inference, 得到 hidden_states
            # 然后根据 hidden_states 计算 logits
            # 将 logits 返回
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            # 当前 decode 模式，并且存在合适的 bs
            # 获取当前 bs 大小
            bs = input_ids.size(0)
            # run 中执行 prepare_decode 时，已设置合适的 context
            context = get_context()
            # 找到比 bs 大的最小的 graph
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            # 获取缓存图计算时使用的输入显存
            graph_vars = self.graph_vars
            # 向缓存的输入显存中填充数据，包括 input_ids, positions, slot_mapping, context_lens, block_tables 等
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            # 使用当前输入数据，重新执行(重演)一次 graph
            graph.replay()
            # 结果会被放在 graph_vars["outputs"] 对应的显存上，送入计算 logits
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
        # 获取一些参数
        config = self.config
        hf_config = config.hf_config
        # 根据最大执行 seq 数与 512 取最小值，作为最大 batch size
        max_bs = min(self.config.max_num_seqs, 512)
        # 根据单个 seq 最大的 token 数计算每个 seq 最多需要多少个 block, 向上取整
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        # cuda graph 是在 decode 过程中使用，每个 batch 的输入只有 1 个（last_token），所以 input_ids 的维度为 batch_size，分配到最大，后续可以使用 [:bs] 复用
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        # cuda graph 是在 decode 过程中使用，每个 batch 的输入只有 1 个（last_token），对应的 position 也只有一个，所以 positions 的维度为 batch_size，分配到最大，后续可以使用 [:bs] 复用
        positions = torch.zeros(max_bs, dtype=torch.int64)
        # cuda graph 是在 decode 过程中使用，每个 batch 的输入只有 1 个（last_token），只需要一个 kvcache 槽位，所以 slot_mapping 的维度为 batch_size，分配到最大，后续可以使用 [:bs] 复用
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        # context_lens 存储的是每个 seq 的长度，维度为 batch_size，分配到最大，后续可以使用 [:bs] 复用
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        # 每个 seq 最多需要 max_num_blocks 个 block, 所以维度为 max_bs x max_num_blocks，分配到最大，后续可以使用 [:bs] 复用
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        # 每个 seq 只会产生一个输出，维度为 hidden_size，分配到最大，后续可以使用 [:bs] 复用
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # 统计所有需要计算的 batch size
        # [1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512]
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        # 用于保存 bs => graph 的映射关系
        self.graphs = {}
        # 计算 graph 过程中需要的显存池，默认从计算 bs 最大的时候获取，bs < max_bs 对应所需的显存应该也较小
        self.graph_pool = None

        # 针对不同的 batch size 逆序循环， 我们可以认为 bs = 512 时需要的显存最大，得到的 graph_pool 最大，对于小点的 bs 可以复用此显存
        # [1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512]
        for bs in reversed(self.graph_bs):
            # 创建 CUDAGraph 对象
            graph = torch.cuda.CUDAGraph()
            # 设置针对特定 bs 大小的 context，当前为 decode 模式
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            # ***** 执行模型 inference, 得到结果存放到 outputs，预热一遍 *****
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])   # warmup
            # ***** 执行模型 inference, 得到结果存放到 outputs，捕获一遍 *****
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs]) # capture
            # 缓存 graph pool 作为后续小 bs 的显存池，无需重新分配
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            # 将 bs => graph 缓存到 self.graphs 中
            self.graphs[bs] = graph
            # 数据同步等待
            torch.cuda.synchronize()
            # 重置 context 信息
            reset_context()

        # 将所有信息缓存到 graph_vars 中
        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )