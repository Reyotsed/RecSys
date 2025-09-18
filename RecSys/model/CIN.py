import torch
import torch.nn as nn
import numpy as np

class CompressedInteractionNet(nn.Module):
    """
    Compressed Interaction Network (CIN) 的 PyTorch 实现。
    这是 xDeepFM 模型的核心组件，用于显式地、向量级地学习高阶特征交叉。
    """
    def __init__(self, num_fields, embedding_dim, cin_layer_sizes):
        """
        初始化 CIN 模块。
        
        参数:
        - num_fields (int): 输入特征域的数量 (m)。
        - embedding_dim (int): Embedding 向量的维度 (D)。
        - cin_layer_sizes (list of int): CIN 每层的特征图数量 (H_k)。
                                       例如 [16, 16, 16] 表示一个3层的CIN，每层输出16个特征图。
        """
        super(CompressedInteractionNet, self).__init__()
        self.num_fields = num_fields
        self.embedding_dim = embedding_dim
        self.cin_layer_sizes = cin_layer_sizes
        
        # H_0 等于原始特征域的数量 m
        self.field_nums = [self.num_fields] + self.cin_layer_sizes

        # 创建所有 CIN 层的 "卷积核" (实际上是用线性层实现的)
        # 每一层都需要一个线性层来将交互张量进行压缩
        self.conv_layers = nn.ModuleList()
        for i in range(len(self.cin_layer_sizes)):
            # 第 k 层的输入维度是 H_{k-1} * H_0
            # 第 k 层的输出维度是 H_k
            in_channels = self.field_nums[i] * self.field_nums[0]
            out_channels = self.field_nums[i+1]
            
            # 使用 Conv1d 更直观，但用 Linear 实现同样的效果，且可能更高效
            # 这里我们用一个线性层来模拟对交互张量的加权求和（压缩）
            self.conv_layers.append(nn.Linear(in_channels, out_channels))

    def forward(self, x):
        """
        CIN 的前向传播过程。
        
        参数:
        - x (torch.Tensor): 输入的 Embedding 向量矩阵。
                           形状: (batch_size, num_fields, embedding_dim)
                           即 (B, m, D)
        
        返回:
        - torch.Tensor: CIN 模块的最终输出向量。
                        形状: (batch_size, sum(cin_layer_sizes))
        """
        batch_size = x.shape[0]
        
        X_0 = x
        X_k = x
        
        pooled_outputs = []

        for i, layer_size in enumerate(self.cin_layer_sizes):
            # 1. 外积与交互 (Outer Product & Interaction)
            #    计算 X_k (来自上一层) 和 X_0 (原始输入) 之间的交互
            
            # --- 这是被修正的地方 ---
            # 使用广播机制进行正确的向量级交互
            # X_k: (B, H_{k-1}, D)  -> unsqueeze -> (B, H_{k-1}, 1, D)
            # X_0: (B, H_0, D)      -> unsqueeze -> (B, 1, H_0, D)
            # 广播乘法后，interaction_tensor 的形状为 (B, H_{k-1}, H_0, D)
            interaction_tensor = X_k.unsqueeze(2) * X_0.unsqueeze(1)
            
            # 2. 压缩 (Compression)
            #    为了使用线性层，我们需要调整张量的形状
            # (B, H_{k-1}, H_0, D) -> permute -> (B, D, H_{k-1}, H_0)
            interaction_tensor = interaction_tensor.permute(0, 3, 1, 2)
            # (B, D, H_{k-1}, H_0) -> reshape -> (B, D, H_{k-1} * H_0)
            interaction_tensor = interaction_tensor.reshape(batch_size, self.embedding_dim, -1)
            
            # 应用 "卷积" (线性层)
            # (B, D, H_{k-1}*H_0) -> reshape -> (B*D, H_{k-1}*H_0)
            input_to_linear = interaction_tensor.reshape(-1, interaction_tensor.shape[-1])
            # (B*D, H_{k-1}*H_0) -> Linear -> (B*D, H_k)
            compressed_vector = self.conv_layers[i](input_to_linear)
            # (B*D, H_k) -> reshape -> (B, D, H_k)
            compressed_vector = compressed_vector.view(batch_size, self.embedding_dim, -1)
            # (B, D, H_k) -> permute -> (B, H_k, D)
            X_k = compressed_vector.permute(0, 2, 1)
            
            # 3. 汇总 (Sum Pooling)
            pooled_output = torch.sum(X_k, dim=2)
            pooled_outputs.append(pooled_output)

        final_output = torch.cat(pooled_outputs, dim=1)
        
        return final_output


class SimplexDeepFM(nn.Module):
    """
    一个简化的 xDeepFM 模型，用于演示 CIN 的用法。
    这个模型只包含 Embedding 层和 CIN 部分。
    """
    def __init__(self, vocab_sizes, embedding_dim, cin_layer_sizes):
        super(SimplexDeepFM, self).__init__()
        self.num_fields = len(vocab_sizes)
        
        # Embedding Layers
        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, embedding_dim) for vocab_size in vocab_sizes
        ])
        
        # CIN Component
        self.cin = CompressedInteractionNet(self.num_fields, embedding_dim, cin_layer_sizes)
        
        # Prediction Layer
        # CIN 的输出维度是所有层大小之和
        cin_output_dim = sum(cin_layer_sizes)
        self.final_linear = nn.Linear(cin_output_dim, 1)

    def forward(self, x):
        """
        参数:
        - x (torch.LongTensor): 输入的类别特征索引。
                                形状: (batch_size, num_fields)
        """
        # 1. 获取 Embedding
        # 将 (B, m) 的索引输入，得到一个 embedding 列表 [(B, D), (B, D), ...]
        field_embeddings = [emb(x[:, i]) for i, emb in enumerate(self.embeddings)]
        
        # 2. 堆叠成 CIN 的输入格式
        # [(B, D), (B, D), ...] -> stack -> (B, m, D)
        cin_input = torch.stack(field_embeddings, dim=1)
        
        # 3. 通过 CIN 模块
        # (B, m, D) -> CIN -> (B, sum(cin_layer_sizes))
        cin_output = self.cin(cin_input)
        
        # 4. 最终预测
        # (B, sum(cin_layer_sizes)) -> Linear -> (B, 1)
        logit = self.final_linear(cin_output)
        
        return torch.sigmoid(logit)


# --- 示例用法 ---
if __name__ == '__main__':
    # --- 1. 定义超参数 ---
    batch_size = 4
    # 假设有5个类别特征字段
    num_fields = 5 
    # 每个字段的词汇表大小（例如，用户ID有100个，物品ID有50个...）
    vocab_sizes = [100, 50, 20, 10, 5]
    embedding_dim = 8
    # 定义一个3层的CIN，每层输出10个特征图
    cin_layer_sizes = [10, 10, 10]

    # --- 2. 创建模型 ---
    model = SimplexDeepFM(vocab_sizes, embedding_dim, cin_layer_sizes)
    print("模型结构:")
    print(model)
    print("-" * 50)

    # --- 3. 创建模拟输入数据 ---
    # 输入是特征的索引，形状为 (batch_size, num_fields)
    # 每个值都在其对应词汇表大小的范围内
    input_data = torch.cat([
        torch.randint(0, size, (batch_size, 1)) for size in vocab_sizes
    ], dim=1)
    
    print(f"输入数据的形状: {input_data.shape}")
    print(f"输入数据示例:\n{input_data}")
    print("-" * 50)
    
    # --- 4. 前向传播 ---
    output = model(input_data)
    
    print(f"CIN 模块的输出维度: {sum(cin_layer_sizes)}")
    print(f"最终输出的形状: {output.shape}")
    print(f"最终输出示例 (概率):\n{output}")
    print("-" * 50)
    
    # --- 5. 验证 CIN 内部的形状变化 (手动调用 CIN 模块) ---
    print("手动验证 CIN 内部形状变化:")
    # 模拟 Embedding 层的输出
    dummy_embeddings = torch.randn(batch_size, num_fields, embedding_dim)
    print(f"CIN 输入形状 (X_0): {dummy_embeddings.shape}")
    
    cin_module = model.cin
    
    X_k = dummy_embeddings
    X_0 = dummy_embeddings
    
    for i, layer_size in enumerate(cin_module.cin_layer_sizes):
        H_k_minus_1 = X_k.shape[1]
        H_0 = X_0.shape[1]
        
        # 交互
        interaction_tensor = X_k.unsqueeze(2) * X_0.unsqueeze(1)
        print(f"第 {i+1} 层 - 交互张量形状: {interaction_tensor.shape} (B, H_{i}, H_0, D)")
        
        # 压缩前的形状变换
        reshaped_tensor = interaction_tensor.permute(0, 3, 1, 2).reshape(batch_size, embedding_dim, -1)
        
        # 压缩
        compressed_vector = cin_module.conv_layers[i](reshaped_tensor.reshape(-1, reshaped_tensor.shape[-1]))
        X_next = compressed_vector.view(batch_size, embedding_dim, -1).permute(0, 2, 1)
        print(f"第 {i+1} 层 - 压缩后输出形状 (X_{i+1}): {X_next.shape} (B, H_{i+1}, D)")
        
        X_k = X_next