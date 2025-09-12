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

情况一：处理 Packed 权重 (if-block)
Python

for k in packed_modules_mapping:
    if k in weight_name:
        v, shard_id = packed_modules_mapping[k]
        param_name = weight_name.replace(k, v)
        param = model.get_parameter(param_name)
        weight_loader = getattr(param, "weight_loader")
        weight_loader(param, f.get_tensor(weight_name), shard_id)
        break
if k in weight_name: 检查 packed_modules_mapping 中的键（如 "qkv_proj"）是否存在于当前从文件中读到的权重名称（如 layers.0.attention.qkv_proj.weight）中。
v, shard_id = packed_modules_mapping[k]: 如果匹配成功，就获取映射的目标名称和分片ID。
param_name = weight_name.replace(k, v): 将文件名中的 packed 名称替换为模型中的实际参数名称。例如，layers.0.attention.qkv_proj.weight 就被转换成了 layers.0.attention.query_key_value.weight。
param = model.get_parameter(param_name): 使用转换后的名称从 model 对象中获取对应的参数对象 (nn.Parameter)。
weight_loader = getattr(param, "weight_loader"): 这是另一个关键点。vLLM 为这些需要特殊处理的参数（如量化参数）附加了一个自定义的 weight_loader 方法。这个方法知道如何处理分片的、量化过的权重。它不会简单地进行数据复制。
weight_loader(param, f.get_tensor(weight_name), shard_id): 调用这个自定义加载器。
param: 目标参数。
f.get_tensor(weight_name): 从文件中实际读取张量数据。
shard_id: 告诉加载器，这个张量应该被加载到目标大参数的哪一个“分片”或区域。

情况二：处理普通权重 (else-block)
Python

else: # 在原始代码中，这是 for 循环正常结束后的 else 块
param = model.get_parameter(weight_name)
weight_loader = getattr(param, "weight_loader", default_weight_loader)
weight_loader(param, f.get_tensor(weight_name))
如果没有在 packed_modules_mapping 中找到任何匹配项，代码就认为这是一个普通的、未被合并的权重。
param = model.get_parameter(weight_name): 直接使用文件中的权重名获取模型参数。
weight_loader = getattr(param, "weight_loader", default_weight_loader): 尝试获取该参数的自定义 weight_loader。如果这个普通参数也没有自定义加载器，getattr 的第三个参数 default_weight_loader 就会作为默认值返回。
default_weight_loader 通常是一个简单的函数，其功能就是 param.data.copy_(loaded_weight)，即将加载的权重数据直接复制到模型参数中。
weight_loader(param, f.get_tensor(weight_name)): 调用加载器（可能是自定义的，也可能是默认的）来加载权重。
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
                print(f"{weight_name}, {f.get_tensor(weight_name).shape}")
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
