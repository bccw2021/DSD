#!/usr/bin/env python3
"""
ONNX模型结构分析工具
分析 gpt2.onnx 的详细网络结构
"""

import onnx
from onnx import numpy_helper
import numpy as np
from collections import defaultdict

def analyze_onnx_model(onnx_path):
    """分析ONNX模型的详细结构"""
    
    print(f"正在加载ONNX模型: {onnx_path}")
    model = onnx.load(onnx_path)
    graph = model.graph
    
    print(f"\n{'='*80}")
    print(f"ONNX模型基本信息")
    print(f"{'='*80}")
    print(f"IR版本: {model.ir_version}")
    print(f"生产者: {model.producer_name} {model.producer_version}")
    print(f"图名称: {graph.name}")
    print(f"ONNX版本: {model.opset_import[0].version}")
    
    # ========== 输入分析 ==========
    print(f"\n{'='*80}")
    print(f"模型输入")
    print(f"{'='*80}")
    for i, input_tensor in enumerate(graph.input):
        # 跳过initializer（权重）
        if input_tensor.name in [init.name for init in graph.initializer]:
            continue
        
        print(f"\n输入 {i+1}: {input_tensor.name}")
        print(f"  类型: {onnx.TensorProto.DataType.Name(input_tensor.type.tensor_type.elem_type)}")
        
        shape = []
        for dim in input_tensor.type.tensor_type.shape.dim:
            if dim.dim_value:
                shape.append(dim.dim_value)
            elif dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append('?')
        print(f"  形状: {shape}")
    
    # ========== 输出分析 ==========
    print(f"\n{'='*80}")
    print(f"模型输出")
    print(f"{'='*80}")
    for i, output_tensor in enumerate(graph.output):
        print(f"\n输出 {i+1}: {output_tensor.name}")
        print(f"  类型: {onnx.TensorProto.DataType.Name(output_tensor.type.tensor_type.elem_type)}")
        
        shape = []
        for dim in output_tensor.type.tensor_type.shape.dim:
            if dim.dim_value:
                shape.append(dim.dim_value)
            elif dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append('?')
        print(f"  形状: {shape}")
    
    # ========== 权重参数分析 ==========
    print(f"\n{'='*80}")
    print(f"模型参数（权重和偏置）")
    print(f"{'='*80}")
    print(f"总参数数量: {len(graph.initializer)}")
    
    total_params = 0
    param_by_type = defaultdict(list)
    
    for init in graph.initializer:
        shape = list(init.dims)
        num_params = np.prod(shape) if shape else 1
        total_params += num_params
        
        # 分类参数
        if 'weight' in init.name.lower():
            param_by_type['weights'].append((init.name, shape, num_params))
        elif 'bias' in init.name.lower():
            param_by_type['biases'].append((init.name, shape, num_params))
        elif 'norm' in init.name.lower() or 'ln' in init.name.lower():
            param_by_type['norm'].append((init.name, shape, num_params))
        else:
            param_by_type['other'].append((init.name, shape, num_params))
    
    print(f"\n总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
    
    # 打印前10个权重
    print(f"\n前10个权重参数:")
    for i, init in enumerate(graph.initializer[:10]):
        shape = list(init.dims)
        num_params = np.prod(shape) if shape else 1
        print(f"  {i+1}. {init.name}")
        print(f"     形状: {shape}, 参数量: {num_params:,}")
    
    # ========== 操作节点分析 ==========
    print(f"\n{'='*80}")
    print(f"网络操作节点")
    print(f"{'='*80}")
    print(f"总节点数: {len(graph.node)}")
    
    # 统计操作类型
    op_types = defaultdict(int)
    for node in graph.node:
        op_types[node.op_type] += 1
    
    print(f"\n操作类型分布:")
    for op_type, count in sorted(op_types.items(), key=lambda x: x[1], reverse=True):
        print(f"  {op_type}: {count}")
    
    # ========== 关键层分析 ==========
    print(f"\n{'='*80}")
    print(f"关键层结构分析")
    print(f"{'='*80}")
    
    # 查找Embedding层
    print(f"\n🔍 查找Embedding层:")
    for node in graph.node[:20]:  # 前20个节点
        if node.op_type in ['Gather', 'Embedding']:
            print(f"  节点: {node.name}")
            print(f"  类型: {node.op_type}")
            print(f"  输入: {node.input}")
            print(f"  输出: {node.output}")
            print()
    
    # 查找MatMul层（Transformer的核心）
    print(f"\n🔍 MatMul操作 (前5个):")
    matmul_count = 0
    for node in graph.node:
        if node.op_type == 'MatMul' and matmul_count < 5:
            print(f"  节点: {node.name}")
            print(f"  输入: {node.input}")
            print(f"  输出: {node.output}")
            matmul_count += 1
            print()
    
    # 查找LayerNorm
    print(f"\n🔍 LayerNorm操作 (前3个):")
    ln_count = 0
    for node in graph.node:
        if 'LayerNorm' in node.op_type or 'InstanceNormalization' in node.op_type:
            if ln_count < 3:
                print(f"  节点: {node.name}")
                print(f"  类型: {node.op_type}")
                print(f"  输入: {node.input}")
                print(f"  输出: {node.output}")
                ln_count += 1
                print()
    
    # 查找输出层
    print(f"\n🔍 输出层 (最后10个节点):")
    for node in graph.node[-10:]:
        print(f"  节点: {node.name}")
        print(f"  类型: {node.op_type}")
        print(f"  输入: {node.input}")
        print(f"  输出: {node.output}")
        print()
    
    # ========== 详细节点信息 ==========
    print(f"\n{'='*80}")
    print(f"完整节点列表（前50个）")
    print(f"{'='*80}")
    for i, node in enumerate(graph.node[:50]):
        print(f"\n节点 {i+1}: {node.name}")
        print(f"  操作: {node.op_type}")
        print(f"  输入: {node.input}")
        print(f"  输出: {node.output}")
        if node.attribute:
            print(f"  属性:")
            for attr in node.attribute:
                print(f"    {attr.name}: {onnx.helper.get_attribute_value(attr)}")
    
    return {
        'model': model,
        'graph': graph,
        'total_params': total_params,
        'op_types': dict(op_types),
        'param_by_type': dict(param_by_type)
    }

if __name__ == '__main__':
    result = analyze_onnx_model('bodyjim/models/gpt2.onnx')
    
    print(f"\n{'='*80}")
    print(f"分析完成！")
    print(f"{'='*80}")
    print(f"总参数量: {result['total_params']:,} ({result['total_params']/1e6:.2f}M)")
    print(f"总节点数: {len(result['graph'].node)}")
    print(f"操作类型数: {len(result['op_types'])}")
