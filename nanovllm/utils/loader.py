import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


"""
模型加载工具
"""

# 默认的权重加载，将待加载的 weight 直接 copy 给对应的 weight，以防参数没有自定义的加载器
def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


"""
getattr(model, "packed_modules_mapping", {}): 这行代码尝试从 model 对象中获取一个名为 packed_modules_mapping 的属性。如果这个属性不存在，就返回一个空字典 {}。
什么是 "Packed Modules"? 在 vLLM 中，为了极致的推理性能，经常会对权重进行量化（例如，将 FP16 的权重转换为 INT8/INT4）。在量化过程中，多个原始的权重矩阵（如 Q、K、V 矩阵）可能会被合并（pack）成一个单一的、更大的量化后权重矩阵。这样做可以优化内存访问和计算效率。
packed_modules_mapping 的作用：这个字典就是用来描述这种“合并”关系的。
键 (key): 通常是合并后（packed）的权重在 safetensors 文件中的名称的一部分。例如，可能是 "qkv_proj"。
值 (value): 是一个元组 (v, shard_id)。
v: 对应模型中原始、未合并的参数名称的一部分。例如，可能是 "query_key_value"。
shard_id: 指示这个分片属于合并后大矩阵的哪个部分（例如，第0、1、2块分别对应Q、K、V）。
举个例子：
假设在文件中有一个权重叫 layers.0.attention.qkv_proj.weight。
packed_modules_mapping 可能包含这样的条目：{"qkv_proj": ("query_key_value", 0)}。
这段代码就会知道，qkv_proj 实际上是模型中 query_key_value 参数的一部分。
"""
def load_model(model: nn.Module, path: str):
    # 获取 packed_modules_mapping （如果存在）
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    # 遍历所有 safetensors 后缀的权重文件
    for file in glob(os.path.join(path, "*.safetensors")):
        # 以安全模式打开权重文件
        with safe_open(file, "pt", "cpu") as f:
            # 遍历文件中的每一个权重
            for weight_name in f.keys():
                # 检查是否为 packed 权重
                for k in packed_modules_mapping:
                    if k in weight_name:
                        # 处理 packed 权重
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    # 处理普通权重
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
