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
    """通用的塔模型 (保持不变)"""
    def __init__(self, input_dim, hidden_dims, output_dim, dropout_rate=0.3):
        super(Tower, self).__init__()
        layers = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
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
    """
    双塔推荐模型 (采用批内负采样进行训练)
    """
    def __init__(self, num_users, num_items, embedding_size, hidden_dims,
                 num_genres, genre_embedding_size=16):
        super(TwoTower, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_size = embedding_size
        self.num_genres = num_genres
        self.genre_embedding_size = genre_embedding_size
        
        # 用户塔组件
        self.user_embedding = nn.Embedding(num_users, embedding_size)
        self.user_tower = Tower(embedding_size, hidden_dims, embedding_size)
        
        # 物品塔组件
        self.item_embedding = nn.Embedding(num_items, embedding_size)
        self.genre_embedding = nn.Embedding(num_genres, genre_embedding_size, padding_idx=0)
        item_tower_input_dim = embedding_size + genre_embedding_size
        self.item_tower = Tower(item_tower_input_dim, hidden_dims, embedding_size)
        
        # 温度参数和向量检索器
        self.temperature = nn.Parameter(torch.tensor(0.07))
        self.item_retriever = VectorRetriever(embedding_size, index_type='flat')
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.genre_embedding.weight)
    
    ## 修改: forward 现在只返回 embeddings，为批内负采样做准备
    def forward(self, user_ids, item_ids, item_genres):
        user_emb = self.get_user_embedding(user_ids)
        item_emb = self.get_item_embedding(item_ids, item_genres)
        return user_emb, item_emb
    
    def get_user_embedding(self, user_ids):
        return self.user_tower(self.user_embedding(user_ids))
    
    def get_item_embedding(self, item_ids, item_genres):
        item_id_emb = self.item_embedding(item_ids)
        genre_embs = self.genre_embedding(item_genres)
        
        mask = (item_genres > 0).float().unsqueeze(-1)
        masked_genre_embs = genre_embs * mask
        summed_genre_embs = masked_genre_embs.sum(dim=1)
        genre_counts = mask.sum(dim=1)
        genre_counts = torch.max(genre_counts, torch.tensor(1.0, device=genre_counts.device))
        
        pooled_genre_emb = summed_genre_embs / genre_counts
        
        combined_features = torch.cat([item_id_emb, pooled_genre_emb], dim=1)
        return self.item_tower(combined_features)

    ## 废除: 不再需要 sample_negatives, contrastive_loss, mixed_loss
    
    def build_item_index(self, all_items_features, device, batch_size=1024):
        self.eval()
        print("构建物品向量索引...")
        
        all_item_embeddings = []
        with torch.no_grad():
            item_ids = torch.arange(self.num_items, device=device)
            # 确保 all_items_features 的索引是 remapped movieId 并且已排序
            genre_ids_padded = torch.tensor(
                np.stack(all_items_features['genres'].values),
                dtype=torch.long, 
                device=device
            )

            for i in range(0, self.num_items, batch_size):
                batch_item_ids = item_ids[i:i+batch_size]
                batch_genres = genre_ids_padded[i:i+batch_size]
                
                batch_embeddings = self.get_item_embedding(batch_item_ids, batch_genres)
                all_item_embeddings.append(batch_embeddings.cpu().numpy())
            
        all_item_embeddings = np.vstack(all_item_embeddings)
        self.item_retriever.build_index(all_item_embeddings, batch_size)
        print(f"索引构建完成！共 {len(all_item_embeddings)} 个物品")
    
    def search_items(self, user_embeddings, k=10):
        if isinstance(user_embeddings, torch.Tensor):
            user_embeddings = user_embeddings.cpu().numpy()
        return self.item_retriever.search(user_embeddings, k)
    
    def recommend(self, user_ids, all_items_features, k=10, device=None):
        if device is None:
            device = next(self.parameters()).device
            
        self.eval()
        
        if not self.item_retriever.is_built:
            self.build_item_index(all_items_features, device)
        
        with torch.no_grad():
            user_ids_tensor = torch.tensor(user_ids, dtype=torch.long, device=device) if isinstance(user_ids, (list, np.ndarray, int)) else user_ids
            if isinstance(user_ids, int):
                user_ids_tensor = user_ids_tensor.unsqueeze(0)

            user_embeddings = self.get_user_embedding(user_ids_tensor)
            scores, item_ids = self.search_items(user_embeddings, k)
            
            return scores, item_ids

    ## 修改: validate 方法使用 Hit Rate 作为评估指标，更直观
    def validate(self, test_user_item_map, all_items_features, k=10, device=None):
        self.eval()
        
        if device is None:
            device = next(self.parameters()).device
        
        # 验证前确保索引是最新的
        if not self.item_retriever.is_built:
            self.build_item_index(all_items_features, device)

        total_hits = 0
        unique_users = list(test_user_item_map.keys())
        
        with torch.no_grad():
            for i in range(0, len(unique_users), 1024): # 用批处理加速验证
                batch_user_ids = unique_users[i:i+1024]
                
                _, recommended_item_ids = self.recommend(
                    batch_user_ids, all_items_features, k=k, device=device
                )
                
                for j, user_id in enumerate(batch_user_ids):
                    ground_truth_items = test_user_item_map[user_id]
                    recommended_set = set(recommended_item_ids[j])
                    if not ground_truth_items.isdisjoint(recommended_set):
                        total_hits += 1

        hit_rate = total_hits / len(unique_users) if unique_users else 0
        return hit_rate

    ## 修改: fit 方法使用批内负采样
    def fit(self, train_data, test_user_item_map, all_items_features, device, epochs, batch_size, scheduler, optimizer, max_grad_norm, 
            validate_every=1, model_save_path='best_two_tower_model.pth', use_amp=False):
        best_metric = -1.0 # Hit Rate 越大越好
        scaler = GradScaler(enabled=(use_amp and device.type == 'cuda'))
        for epoch in range(epochs):
            self.train()
            total_loss = 0
            
            shuffled_train_data = train_data.sample(frac=1).reset_index(drop=True)

            for i in range(0, len(shuffled_train_data), batch_size):
                batch_data = shuffled_train_data.iloc[i:i+batch_size]
                if len(batch_data) < 2: continue

                user_ids = torch.tensor(batch_data['userId'].values, dtype=torch.long, device=device)
                item_ids = torch.tensor(batch_data['movieId'].values, dtype=torch.long, device=device)
                
                # 注意：这里也需要从 DataFrame 中获取 genres
                item_genres_list = batch_data['genres'].tolist()
                item_genres = torch.tensor(item_genres_list, dtype=torch.long, device=device)
                
                optimizer.zero_grad()
                
                with torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == 'cuda')):
                    user_embeddings, item_embeddings = self.forward(user_ids, item_ids, item_genres)
                    scores = torch.matmul(user_embeddings, item_embeddings.T).to(torch.float32) / self.temperature
                    
                    # (假负例屏蔽逻辑不变)
                    batch_size_ = user_ids.shape[0]
                    non_diagonal_mask = ~torch.eye(batch_size_, dtype=torch.bool, device=device)
                    false_negatives_mask = non_diagonal_mask & (user_ids.unsqueeze(1) == user_ids.unsqueeze(0))
                    scores = scores.masked_fill(false_negatives_mask, -1e9)
                    
                    labels = torch.arange(batch_size_, device=device)
                    loss = F.cross_entropy(scores, labels)

                # --- 修改反向传播和优化器步骤 ---
                # 使用 scaler 来缩放损失并反向传播
                scaler.scale(loss).backward()
                # ------------------------------------

                if i == 0 and epoch % 5 == 0: # 每5个epoch检查一次第一个batch
                    user_grad = self.user_embedding.weight.grad.abs().sum() if self.user_embedding.weight.grad is not None else 0
                    item_grad = self.item_embedding.weight.grad.abs().sum() if self.item_embedding.weight.grad is not None else 0                    
                    print(f"[梯度检查 @ Epoch {epoch+1}] User Emb Grad Sum: {user_grad}, Item Emb Grad Sum: {item_grad}")

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item()

            num_batches = len(shuffled_train_data) // batch_size + 1
            avg_loss = total_loss / num_batches
            current_lr = optimizer.param_groups[0]['lr']
            
            if (epoch + 1) % validate_every == 0:
                self.eval()
                # 验证前，使用更新后的模型权重重建索引
                self.build_item_index(all_items_features, device, batch_size=batch_size)
                
                hit_rate = self.validate(test_user_item_map, all_items_features, k=10, device=device)
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_loss:.4f}, Val HR@10: {hit_rate:.4f}, LR: {current_lr:.6f}")
                
                if hit_rate > best_metric:
                    best_metric = hit_rate
                    # print(f"  -> 新的最佳验证命中率: {hit_rate:.4f}，正在保存模型...")
                    torch.save(self.state_dict(), model_save_path)
                
                self.train() 
            else:
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
            
            # 学习率调度器可以监控验证指标或训练损失
            # 监控验证命中率更好
            if (epoch + 1) % validate_every == 0:
                scheduler.step(hit_rate)
            else:
                scheduler.step(avg_loss) # 如果不验证，则按损失调整
        
        print(f"训练完成！最佳验证命中率: {best_metric:.4f}")
        if best_metric != -1.0:
            self.load_state_dict(torch.load(model_save_path))
        return self