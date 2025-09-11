from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    def __init__(self, config: Config):
        # 同一批次中，最大的 seq 数
        self.max_num_seqs = config.max_num_seqs
        # 同一批次当中，所有的 tokens 最大个数
        self.max_num_batched_tokens = config.max_num_batched_tokens
        # eos 标签，停止符
        self.eos = config.eos
        # Block 管理对象
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # 缓存待处理的 seqs 的队列
        self.waiting: deque[Sequence] = deque()
        # 缓存正在执行的 seqs 的队列
        self.running: deque[Sequence] = deque()

    # 没有待处理的 seqs 和正在处理的 seqs, 说明所有任务全部结束了
    def is_finished(self):
        return not self.waiting and not self.running

    # 新增一个新的 seq, 将其添加到 waiting 中
    def add(self, seq: Sequence):
        self.waiting.append(seq)

    """
    schedule 分为两个阶段，prefill 阶段，decode 阶段，两者独立进行，并且 prefill 优先
    llm_engine.step
    """
    def schedule(self) -> tuple[list[Sequence], bool]:
        # prefill
        # 首先是 prefill 过程
        # scheduled_seqs 用于保存当前新增的 seqs, 刚刚从 waiting 中抛出，放入 running 中，还未进行处理
        scheduled_seqs = []
        # num_seqs 用于记录当前新增的 seqs 条数
        num_seqs = 0
        # 用于记录当前新增的 token 数量
        num_batched_tokens = 0
        # 当前 waiting 非空，并且待处理的 seqs 数量未达到最大值
        while self.waiting and num_seqs < self.max_num_seqs:
            # 从 waiting 中抛出第一条
            seq = self.waiting[0]
            # 计算已经新增的 token + 当前 seq 的 token 数，有没有达到最大 batch token 数，并且 block manager 还足够 seqs 分配
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break
            # 前置条件均满足，准备处理当前 seqs, 首先更新 num_seqs
            num_seqs += 1
            # 通过 block manager 为 seq 分配 block
            self.block_manager.allocate(seq)
            # 当前 seq 对应的 block 分配完毕后，计算当前累计分配了多少个 tokens, 新增部分为当前 seq 的 token 数 - 当前句使用缓存中的 token 数，后者因为复用已有数据，没有真实产生消耗
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            # 更正当前 seq 的状态为 WAITING => RUNNING
            seq.status = SequenceStatus.RUNNING
            # 当前 waiting 的首个 seq 已经处理，从 waiting 中抛出
            self.waiting.popleft()
            # 将当前 seq 添加到 running 的尾部
            self.running.append(seq)
            # 将当前 seq 添加到 scheduled_seqs (已安排 running 计划)
            scheduled_seqs.append(seq)
        # 经过上面的处理，如果 prefill 过程存在待处理的 seqs, 直接返回，并将 prefill 状态为 True
        if scheduled_seqs:
            return scheduled_seqs, True
        
        # decode
        # 此处，说明当前没有 prefill 过程，进入 running 状态
        # not is_finished => step => scheduler, 所以走到此处， waiting 为空，且初始状态 running 必不为空
        # 如果当前没有到达最大待处理句子数
        while self.running and num_seqs < self.max_num_seqs:
            # 从 running 中抛出最左边的一个 seq, 作为待处理对象
            seq = self.running.popleft()
            # running 过程每次只会处理一个 token (单个 batch), seq 此时需要进一步 decode, 说明上一个 token 没有达到 finished 状态
            # can_append 将上一次 step 得到的结果添加到 block 中，延迟 block 塞入，因为上一个 token 如果不需要进一步产生新的 token, 塞入 block 是一种浪费
            # 如果不能新增 token
            while not self.block_manager.can_append(seq):
                # 当前资源紧张，如果当前 running 不为空，将 running 的最后一个抛出，重置为 waiting 状态
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    # 如果当前 running 为空，将当前 seq 重置为 waiting 状态
                    self.preempt(seq)
                    break
            else:
                # 如果可以新增 token, 接受当前 seq, 尝试对因上一 step 产生了新的 token, 导致 block 可能产生的变化负责
                # 并最终将其放到 scheduled_seqs 中
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        # 来到此处，scheuled_seqs 必然不为空
        assert scheduled_seqs
        # 将 schedule_seqs 重新放到 running 中，注意此处有 reversed, 因为 deque.extendleft(list) 可以理解为从 list 中
        # 一个一个取出，放到 running 中，所以结果会逆序，故此处对 scheduled_seqs 先 reversed, 再进行 extendleft, 可以保证顺序
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    # 当前资源比较紧张，将当前 seq 重置为 waiting 状态，将 seq 相关的 block 给释放掉，并将 seq 对象放到 waiting 的最开始位置
    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    # 得到 token 之后，进行后处理
    # llm_engine -> step
    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        # seqs 与生成的 token_ids 是 1-1 对应的
        for seq, token_id in zip(seqs, token_ids):
            # 将新生成的 token append 到 seq 中
            seq.append_token(token_id)
            # 场景1： 如果没有设置忽略 eos 并且当前是 eos，场景2：新生成的 token 数达到最大 token 数
            # 结束当前 seq, 1、 设置 seq 的状态为 FINISHED, 2、 将 seq 使用的 block 全部释放， 3、将 seq 从 running 中移除
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)