import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score


class DIN(nn.Module):
    def __init__(self, num_users, num_items, embedding_size, 
                 activation_unit_hidden_dims, dnn_hidden_dims, drop_out_rate=0.3):
        super(DIN, self).__init__()

        # --- Embedding Layers ---
        self.user_embedding = nn.Embedding(num_embeddings=num_users, embedding_dim=embedding_size)
        self.item_embedding = nn.Embedding(num_embeddings=num_items, embedding_dim=embedding_size)

        # --- Activation Unit ---
        # 职责：计算历史商品与候选商品的相关性得分
        # 输入维度：(e_hist, e_cand, e_hist-e_cand, e_hist*e_cand) 拼接
        activation_unit_layers = []
        input_dim = embedding_size * 4
        # 构建隐藏层
        for hidden_dim in activation_unit_hidden_dims:
            activation_unit_layers.append(nn.Linear(input_dim, hidden_dim))
            activation_unit_layers.append(nn.PReLU())
            activation_unit_layers.append(nn.Dropout(drop_out_rate))
            input_dim = hidden_dim
        # 构建输出层 (输出一个原始得分，无激活函数)
        activation_unit_layers.append(nn.Linear(input_dim, 1))
        self.activation_unit = nn.Sequential(*activation_unit_layers)

        # --- Final DNN (MLP) ---
        # 职责：融合所有信息，预测最终CTR
        # 输入维度：(user_emb, item_emb, weighted_history_emb) 拼接
        dnn_layers = []
        input_dim = embedding_size * 3
        # 构建隐藏层
        for hidden_dim in dnn_hidden_dims:
            dnn_layers.append(nn.Linear(input_dim, hidden_dim))
            dnn_layers.append(nn.PReLU())
            dnn_layers.append(nn.Dropout(drop_out_rate))
            input_dim = hidden_dim
        # 构建输出层 (输出一个logit，无激活函数)
        dnn_layers.append(nn.Linear(input_dim, 1))
        self.dnn = nn.Sequential(*dnn_layers)

        # 权重初始化（这是一个好习惯）
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        for layer in self.activation_unit:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
                    
        for layer in self.dnn:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

    def forward(self, user_id, item_id, history_seq, history_mask):
        ### --- 修改：函数签名增加了 history_mask，并统一了命名 --- ###
        
        # --- 1. Embedding Lookup ---
        # user_id: [B] -> user_emb: [B, E]
        user_emb = self.user_embedding(user_id)
        # item_id: [B] -> item_emb: [B, E]
        item_emb = self.item_embedding(item_id)
        # history_seq: [B, L] -> history_emb: [B, L, E]
        history_emb = self.item_embedding(history_seq)
        
        # --- 2. Attention Mechanism ---
        # 2.1. 准备 Activation Unit 的输入 (这部分保持不变)
        seq_len = history_emb.shape[1]
        item_emb_expanded = item_emb.unsqueeze(1).expand(-1, seq_len, -1)
        
        din_input = torch.cat([
            item_emb_expanded, 
            history_emb, 
            item_emb_expanded - history_emb, 
            item_emb_expanded * history_emb
        ], dim=2)
        
        # 2.2. 计算原始注意力得分 (这部分保持不变)
        # din_input: [B, L, 4*E] -> activation_unit -> [B, L, 1] -> squeeze -> [B, L]
        attention_score = self.activation_unit(din_input).squeeze(-1)
        
        # --- 2.3. 应用掩码 (这是核心修改) --- ###
        # history_mask 的形状是 [B, L]，填充位为0，有效位为1
        # 我们将填充位(mask==0)的得分设置成一个极小的负数
        attention_score = attention_score.masked_fill(history_mask == 0, -1e9)
        
        # 2.4. 应用 Softmax 得到权重 (之前是2.3)
        # 经过掩码处理后，填充位的权重将无限趋近于0
        attention_weights = torch.softmax(attention_score, dim=1)
        
        # 2.5. 加权求和 (之前是2.4)
        # history_emb: [B, L, E]
        # attention_weights.unsqueeze(-1): [B, L, 1]
        # weighted_history_emb: [B, L, E]
        weighted_history_emb = history_emb * attention_weights.unsqueeze(-1)
        
        # [B, L, E] -> sum(dim=1) -> [B, E]
        final_interest_vector = torch.sum(weighted_history_emb, dim=1)
        
        # --- 3. Final MLP ---
        # 3.1. 拼接所有特征 (这部分保持不变)
        # [B, E], [B, E], [B, E] -> cat -> [B, 3 * E]
        mlp_input = torch.cat([user_emb, item_emb, final_interest_vector], dim=1)
        
        # 3.2. 送入DNN进行预测 (这部分保持不变)
        prediction = self.dnn(mlp_input)
        
        # [B, 1] -> squeeze -> [B]
        return prediction.squeeze(1)
    

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()  # 将模型设置为训练模式
    total_loss = 0.0
    
    # 使用tqdm显示进度条
    for batch_data in tqdm(dataloader, desc="训练中"):
        # 将批次数据中的每个张量移动到目标设备 (例如, GPU)
        for key in batch_data:
            batch_data[key] = batch_data[key].to(device)
            
        # --- 针对DIN的训练逻辑 (使用BPR Loss) ---
        # 这种方法更符合我们之前的讨论：只用正样本构建Dataset，负样本动态采样
        pos_item = batch_data['pos_item_id']
        neg_item = batch_data['neg_item_id']

        # 对正样本进行前向传播
        pos_scores = model(batch_data['user_id'], pos_item, batch_data['history_seq'], batch_data['history_mask'])
        # 对负样本进行前向传播
        neg_scores = model(batch_data['user_id'], neg_item, batch_data['history_seq'], batch_data['history_mask'])
        
        # 使用BPR Loss (贝叶斯个性化排序损失)
        # 核心思想是让正样本的得分远高于负样本的得分
        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores)).mean()

        # --- 标准的反向传播步骤 ---
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(dataloader)
    print(f"平均训练损失: {avg_loss:.4f}")
    return avg_loss


def evaluate(model, dataloader, device):
    model.eval()  # 将模型设置为评估模式
    all_labels = []
    all_predictions = []
    
    with torch.no_grad():  # 禁用梯度计算，以加速并节省内存
        for batch_data in tqdm(dataloader, desc="评估中"):
            # 这个dataloader应该产生带有明确标签(0或1)的样本
            # 这就是你的 val_df 和 test_df (包含label 0和1) 发挥作用的地方！
            labels = batch_data['label'].cpu().numpy()
            for key in batch_data:
                batch_data[key] = batch_data[key].to(device)
            # 前向传播
            # 这里的 **batch_data 会自动解包成 model forward 函数需要的参数
            predictions = model(batch_data['user_id'], batch_data['pos_item_id'], batch_data['history_seq'], batch_data['history_mask'])
            # 模型的输出是logit，需要通过sigmoid转换为概率
            predictions = torch.sigmoid(predictions).cpu().numpy()
            
            all_labels.extend(labels)
            all_predictions.extend(predictions)
            
    # 计算AUC
    auc = roc_auc_score(all_labels, all_predictions)
    print(f"验证集AUC: {auc:.4f}")
    return auc