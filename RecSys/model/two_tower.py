import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from collections import defaultdict
from torch.amp import GradScaler, autocast
try:
    from .vector_retriever import VectorRetriever
except ImportError:
    from vector_retriever import VectorRetriever

class Tower(nn.Module):
    """通用的塔模型 (保持不变，这是你希望保留的DNN结构)"""
    def __init__(self, input_dim, hidden_dims, output_dim, dropout_rate=0.2):
        super(Tower, self).__init__()
        layers = []
        current_dim = input_dim
        # 如果没有隐藏层，则直接连接输入和输出
        if not hidden_dims:
            layers.append(nn.Linear(current_dim, output_dim))
        else:
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.Linear(current_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate)
                ])
                current_dim = hidden_dim
            layers.append(nn.Linear(current_dim, output_dim))
        
        self.dnn = nn.Sequential(*layers)

    def forward(self, x):
        x = self.dnn(x)
        x = F.normalize(x, p=2, dim=1)
        return x

class TwoTower(nn.Module):
    def __init__(self, num_users, num_items, embedding_size, hidden_dims,
                 num_genres, genre_embedding_size=16, logit_scale_init=0.07):  # 降低初始值
        super(TwoTower, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_size = embedding_size
        self.num_genres = num_genres
        self.genre_embedding_size = genre_embedding_size
        
        # 关键修改: 在Embedding层增加max_norm=1.0，这对于稳定DNN塔至关重要
        self.user_embedding = nn.Embedding(num_users, embedding_size, max_norm=1.0)
        self.item_embedding = nn.Embedding(num_items, embedding_size, max_norm=1.0)
        self.genre_embedding = nn.Embedding(num_genres, genre_embedding_size, padding_idx=0, max_norm=1.0)
        
        # 保持你原有的完整Tower结构
        self.user_tower = Tower(embedding_size, hidden_dims, embedding_size)
        item_tower_input_dim = embedding_size + genre_embedding_size
        self.item_tower = Tower(item_tower_input_dim, hidden_dims, embedding_size)
        
        # 修改logit_scale初始化，使用更小的值
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / logit_scale_init))
        
        self.item_retriever = VectorRetriever(embedding_size, index_type='flat')
        self._init_weights()
    
    def _init_weights(self):
        # 使用更保守的初始化
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.genre_embedding.weight, mean=0.0, std=0.1)
        
        for tower in [self.user_tower, self.item_tower]:
            for layer in tower.dnn:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, mean=0.0, std=0.1)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0)
    
    def forward(self, user_ids, item_ids, item_genres):
        user_emb = self.get_user_embedding(user_ids)
        item_emb = self.get_item_embedding(item_ids, item_genres)
        return user_emb, item_emb
    
    def compute_similarity(self, user_emb, item_emb):
        """计算用户和物品的相似度，使用logit_scale进行缩放"""
        # 计算余弦相似度
        similarity = torch.matmul(user_emb, item_emb.T)
        # 使用logit_scale进行缩放，防止梯度爆炸
        logit_scale = torch.clamp(self.logit_scale.exp(), max=100.0)  # 限制最大值
        return similarity * logit_scale
    
    def get_user_embedding(self, user_ids):
        return self.user_tower(self.user_embedding(user_ids))
    
    def get_item_embedding(self, item_ids, item_genres):
        item_id_emb = self.item_embedding(item_ids)
        genre_embs = self.genre_embedding(item_genres)
        
        mask = (item_genres > 0).float().unsqueeze(-1)
        summed_genre_embs = (genre_embs * mask).sum(dim=1)
        genre_counts = mask.sum(dim=1).clamp(min=1)
        pooled_genre_emb = summed_genre_embs / genre_counts
        
        combined_features = torch.cat([item_id_emb, pooled_genre_emb], dim=1)
        return self.item_tower(combined_features)

    # build_item_index, recommend, validate 方法保持不变
    def build_item_index(self, all_items_features, device, batch_size=2048):
        self.eval()
        # print("构建物品向量索引...")
        all_item_embeddings = []
        with torch.no_grad():
            item_ids = torch.arange(self.num_items, device=device)
            genre_values = np.stack(all_items_features['genres'].values)
            genre_ids_padded = torch.tensor(genre_values, dtype=torch.long, device=device)

            for i in range(0, self.num_items, batch_size):
                batch_item_ids = item_ids[i:i+batch_size]
                batch_genres = genre_ids_padded[i:i+batch_size]
                batch_embeddings = self.get_item_embedding(batch_item_ids, batch_genres)
                all_item_embeddings.append(batch_embeddings.cpu().numpy())
            
        all_item_embeddings = np.vstack(all_item_embeddings)
        self.item_retriever.build_index(all_item_embeddings)
        # print(f"向量索引构建完成，包含 {len(all_item_embeddings)} 个物品")
    
    def recommend(self, user_ids, all_items_features, k=10, device=None):
        if device is None: device = next(self.parameters()).device
        self.eval()
        if not self.item_retriever.is_built:
            self.build_item_index(all_items_features, device)
        with torch.no_grad():
            if isinstance(user_ids, int): user_ids = [user_ids]
            user_ids_tensor = torch.tensor(user_ids, dtype=torch.long, device=device)
            user_embeddings = self.get_user_embedding(user_ids_tensor)
            # 在搜索时应用logit_scale
            logit_scale = torch.clamp(self.logit_scale.exp(), max=100.0).item()
            scores, item_ids = self.item_retriever.search(user_embeddings.cpu().numpy(), k)
            # 对搜索得到的分数应用logit_scale
            scores = scores * logit_scale
        return scores, item_ids

    def validate(self, test_user_item_map, all_items_features, k=10, device=None):
        self.eval()
        if device is None: device = next(self.parameters()).device
        self.build_item_index(all_items_features, device)
        total_hits, total_users = 0.0, 0
        unique_users = list(test_user_item_map.keys())
        
        with torch.no_grad():
            for i in range(0, len(unique_users), 1024):
                batch_user_ids = unique_users[i:i+1024]
                _, recommended_item_ids = self.recommend(batch_user_ids, all_items_features, k=k, device=device)
                for j, user_id in enumerate(batch_user_ids):
                    ground_truth_items = test_user_item_map[user_id]
                    if not ground_truth_items: continue
                    recommended_set = set(recommended_item_ids[j])
                    hits = len(ground_truth_items & recommended_set)
                    # Hit Rate: 1 if hits > 0, 0 otherwise
                    total_hits += 1.0 if hits > 0 else 0.0
                    total_users += 1  # 只计算有ground truth的用户
        return total_hits / total_users if total_users > 0 else 0

    # 核心训练循环: 新增warmup_epochs参数
    def fit(self, train_data, test_user_item_map, all_items_features, device, epochs, batch_size, scheduler, optimizer, max_grad_norm, 
            validate_every=1, model_save_path='best_two_tower_model.pth', use_amp=False, warmup_epochs=5):
        best_metric = -1.0
        scaler = GradScaler(enabled=(use_amp and device.type == 'cuda'))
        peak_lr = optimizer.param_groups[0]['lr']

        # 获取对应数据类型的最小值，用于填充
        amp_enabled = use_amp and device.type == 'cuda'
        autocast_dtype = torch.float16 if amp_enabled else torch.float32
        fill_value = torch.finfo(autocast_dtype).min

        for epoch in range(1, epochs + 1):
            # --- 学习率预热逻辑 ---
            if epoch <= warmup_epochs:
                new_lr = peak_lr * (epoch / warmup_epochs)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = new_lr

            self.train()
            total_loss = 0
            shuffled_train_data = train_data.sample(frac=1).reset_index(drop=True)

            for i in range(0, len(shuffled_train_data), batch_size):
                batch_data = shuffled_train_data.iloc[i:i+batch_size]
                if len(batch_data) < 2: continue

                user_ids = torch.tensor(batch_data['userId'].values, dtype=torch.long, device=device)
                item_ids = torch.tensor(batch_data['movieId'].values, dtype=torch.long, device=device)
                item_genres_list = batch_data['genres'].tolist()
                item_genres = torch.tensor(item_genres_list, dtype=torch.long, device=device)

                optimizer.zero_grad()
                
                with autocast(device_type=device.type, enabled=(use_amp and device.type == 'cuda')):
                    user_embeddings, item_embeddings = self.forward(user_ids, item_ids, item_genres)
                    scores = self.compute_similarity(user_embeddings, item_embeddings)
                    
                    batch_size_ = user_ids.shape[0]
                    # 恢复原来的负采样策略
                    false_negatives_mask = (~torch.eye(batch_size_, dtype=torch.bool, device=device)) & (user_ids.unsqueeze(1) == user_ids.unsqueeze(0))
                    scores.masked_fill_(false_negatives_mask, fill_value)
                    
                    labels = torch.arange(batch_size_, device=device)
                    loss = F.cross_entropy(scores.to(torch.float32), labels)

                scaler.scale(loss).backward()
                
                # 梯度检查
                if i == 0 and (epoch - 1) % 5 == 0:
                    total_grad_norm = 0.0
                    grad_info = []
                    
                    for name, param in self.named_parameters():
                        if param.grad is not None:
                            param_grad_norm = param.grad.data.norm(2).item()
                            total_grad_norm += param_grad_norm ** 2
                            
                            if 'embedding' in name or 'logit_scale' in name:
                                grad_info.append(f"{name}: {param_grad_norm:.4f}")
                    
                    total_grad_norm = total_grad_norm ** 0.5
                    
                    print(f"[梯度检查 @ Epoch {epoch}]")
                    print(f"  总梯度范数: {total_grad_norm:.4f}")
                    if grad_info:
                        print(f"  关键层梯度: {', '.join(grad_info)}")

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item()

            num_batches = (len(shuffled_train_data) + batch_size - 1) // batch_size
            avg_loss = total_loss / num_batches
            current_lr = optimizer.param_groups[0]['lr']
            
            if epoch % validate_every == 0:
                hit_rate = self.validate(test_user_item_map, all_items_features, k=10, device=device)
                print(f"Epoch {epoch}/{epochs}, Train Loss: {avg_loss:.4f}, Val Hit_Rate@10: {hit_rate:.4f}, LR: {current_lr:.6f}")
                
                if hit_rate > best_metric:
                    best_metric = hit_rate
                    torch.save(self.state_dict(), model_save_path)
                
                if epoch > warmup_epochs:
                    scheduler.step(hit_rate)
            else:
                print(f"Epoch {epoch}/{epochs}, Train Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
        
        print(f"训练完成！最佳验证Hit Rate: {best_metric:.4f}")
        if best_metric != -1.0:
            self.load_state_dict(torch.load(model_save_path))