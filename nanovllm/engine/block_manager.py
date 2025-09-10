from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


"""
Block: 定义 Block 对象结构
BlockManager: 定义 Block 对象的管理方式
"""

class Block:
    def __init__(self, block_id):
        # 初始化，设置当前 block_id，唯一，可追溯
        self.block_id = block_id
        # 当前 block 被多少个 Sequence(Request) 引用，当其为 0 时，可释放
        self.ref_count = 0
        # 当前 block 存满后会计算 hash 值，用于快速判断是否 2 个 block 相等，
        self.hash = -1
        # 当前 block 实际存放了哪些 token id
        self.token_ids = []

    # block 更新操作，主要更新 hash 值，token 列表
    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    # block 重置操作，设置 ref count 为 1， 重置 hash 为 -1， 置空 token 列表
    # allocate => reset 操作，说明就将被使用，直接更新 ref = 1
    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


"""
BlockManager: 全局唯一的 Block 管理类，管理所有 block 的操作
"""
class BlockManager:
    # 当前创建多少个（num_blocks） block, 每个 block 可以存储多少个（block_size） token
    def __init__(self, num_blocks: int, block_size: int):
        # 每个 block 存储多少个 token
        self.block_size = block_size
        # 创建 block 列表，共计 num_block 个元素，每个元素均为 Block 对象
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # 缓存 hash => block_id 的 dict
        self.hash_to_block_id: dict[int, int] = dict()
        # 双向的队列，用于缓存所有空闲的 block 的 id，初始化为 0 ~ num_blocks - 1, 每次从左边 pop
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # 缓存已经使用的 block_id，使用 set 保证无重复元素
        self.used_block_ids: set[int] = set()

    # 当某个 block 被放满之后，计算 hash 值, 将 token list 转换成 np array, 通过 xxhash xxh64 计算
    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    # block 分配器，将 block_id 对应的 block 分配出去，因为 block 是初始化状态，所以 reference == 0
    # block 需要 reset 之后才能使用
    # 同时将对应的 block_id 从 free 中移除，放到 used 中
    # 最后返回 block 对象
    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    # block 释放器，当前传入的 block_id 对应的 reference == 0，否则说明还有关联，不能释放
    # 同时将对应的 block_id 从 used 中移除，追加到 free 的最后
    def _deallocate_block(self, block_id: int) -> Block:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # 当前剩余的 block 是否足够 seq 所需的 block 数
    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    """
    传入 seq 分配实际的 block, 对于每个 seq 来说，此函数只会执行一次
    """
    def allocate(self, seq: Sequence):
        # 此函数对于 seq 只会执行一次，所以执行的时候，seq.block_table 肯定还未赋值
        assert not seq.block_table
        # 准备计算 hash 值
        h = -1
        cache_miss = False
        # 根据 seq 计算出来的所需的 block 数进行循环
        for i in range(seq.num_blocks):
            # 获取 seq 计算出的对应 seq.block-i 的 token 列表
            token_ids = seq.block(i)
            # 如果当前获取的 token 数需要一个完整的 block 进行存储，计算对应的 hash 值，否则不计算
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            # 根据计算出来的 hash 值，尝试从 hash_to_block_id 中搜索，查看是否有可以复用的 block
            block_id = self.hash_to_block_id.get(h, -1)
            # 如果没有找到，或者找到的对应的 block_id 存储的 token_ids 与当前的 token_ids 不一致，说明没有命中缓存
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True
            # 如果没有命中缓存，从 free 中抛出第一个 block 对象，进行 allocate 操作
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                # 如果命中缓存，将命中的 token 累计数目保存到 seq.num_cached_tokens
                seq.num_cached_tokens += self.block_size
                # 如果命中的 block_id 在 used 中，获取对应的 block, 更新 ref
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    # 如果不在 used 中，重新进行 allocate 操作
                    # 此种场景在于 block 使用完后，被放到 free 中了，但是 block id 并没有在 deallocate_block 时从 hash 中清除掉
                    # 同时 deallocate_block 时，也没有将 block 中的 token_ids 清除
                    block = self._allocate_block(block_id)
            # 如果计算出了 hash 值，更新 block 信息，并将 h => block_id 添加到 hash_to_block_id 中
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            # block_id 在 seq 中被使用，故缓存 id 到 block_table 中
            seq.block_table.append(block_id)

    # 当前 seq 已完成使命，将要删除对应的缓存 block
    # 逆向遍历 seq 缓存的所有 block_id => block, 减少 ref_count, 如果变成 0， 执行 deallocate 操作
    # 最后更新 seq 当前缓存的 token 数，并清空 block_table
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    """
    判断当前是否还有空间去做 append 操作，延迟分配的一种做法
    1、 此函数只在 decode 之前去判断
    2、 只有当前 seq 中的 token 个数多出来一个，并且还需要继续 decode (如没有到达 eos) 时，才需要考虑真正的分配一个 block 出来
    3、 当 token 个数多出来一个时，len(seq) % self.block_size == 1 为 True (1), 此时需要 free 中至少存在 1 个 block 才能正常分配，返回 true
    4、 其他场景下，无需真正的分配，所以该函数一直成立
    """
    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    """
    真正的 append block 的过程
    1、 拿到 seq 的 block table, 获取到最后一个 block
    2、 当前 seq 的大小正好只有一个剩余时，最后一个 block 在上一步已满，故已计算好 hash，从 free pop 出第一个， allocate 一个 block 出来，并添加到 block_table 中
    3、 当前 seq 的大小刚好填满最后一个 block 时，其 hash 还没有计算，获取 seq 最后一个 block, 并计算 hash (如果前面没有 block prefix=-1, 否则以前一个 block 的 hash 作为 prefix)
    4、 计算好 hash 之后，直接更新 hash 和 token 列表
    5、 如果不属于上述两种情况，hash 必须为 -1
    """
    def may_append(self, seq: Sequence):
        # 获取 seq 的 block table, 并找到 last_block
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        # 2
        if len(seq) % self.block_size == 1:
            assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        # 3
        elif len(seq) % self.block_size == 0:
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks - 1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        # 5
        else:
            assert last_block.hash == -1
