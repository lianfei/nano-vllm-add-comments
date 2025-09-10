from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams

# Sequence 的状态，包括等待、运行和完成，可等价于任务、请求看待
class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    # 全局参数， block_size 每个 block 包含的 token 数量， counter 用于生成唯一的 seq_id
    block_size = 256
    counter = count()

    # 输入 token_ids 和采样的参数
    def __init__(self, token_ids: list[int], sampling_params=SamplingParams()):
        # 初始化给一个唯一的 seq_id, 设置状态为等待状态，并将 token_ids 复制一份作为处理内容
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        # 记录最后一个 token_id, 记录当前有多少个 token, 并将此作为 prompt 部分的 token, prompt 部分不会被修改
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        # 计算过程中，缓存的 token 数量
        self.num_cached_tokens = 0
        # 每个 sequence 可能会分配到几个 block, 对应的 block id 会被记录在 block table 中
        self.block_table = []
        # 记录 sampling 参数，包括 temperature、max_tokens 和 ignore_eos
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    # 总的 token 的长度
    def __len__(self):
        return self.num_tokens

    # 获取第 key 个 token
    def __getitem__(self, key):
        return self.token_ids[key]

    # 当前 Sequence 是否达到结束状态
    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    # 当前 decode 出来的 token 数，使用总 token 数 - promopt 部分的 tokens 数
    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    # 获取 prompt 部分的 token 内容
    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    # 获取 decode 出来的 token 内容
    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    # 计算缓存使用的 block 数
    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    # 计算总共使用的 block 数
    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    # 计算最后一个 block 中存在的 token 数
    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    # 获取第 i 个 block 中缓存的 token
    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    # 添加一个 token, 更新 token_ids, last_token 和 num_tokens
    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    # get/set num_tokens, num_prompt_tokens, num_cached_tokens, block_table, token_ids or last_token
    def __getstate__(self):
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table,
                self.token_ids if self.num_completion_tokens == 0 else self.last_token)

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]
        else:
            self.last_token = state[-1]