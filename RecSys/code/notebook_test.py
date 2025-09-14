# 在notebook中直接使用的测试代码
# 复制以下代码到您的notebook中

import torch
import numpy as np
import pandas as pd
import time

def evaluate_model_in_notebook(model, test_data, all_items_features, device, k_list=[5, 10, 20, 50]):
    """
    在notebook中评估模型的函数
    """
    print("开始模型评估...")
    print("=" * 50)
    
    model.eval()
    
    # 确保索引已构建
    if not model.item_retriever.is_built:
        print("构建物品索引...")
        model.build_item_index(all_items_features, device, batch_size=1024)
    
    results = {}
    test_users = test_data['userId'].unique()
    
    print(f"评估用户数: {len(test_users)}")
    
    with torch.no_grad():
        for k in k_list:
            print(f"\n评估 K={k}...")
            
            precision_scores = []
            recall_scores = []
            hit_rates = []
            
            # 批量处理用户
            batch_size = 100
            for i in range(0, len(test_users), batch_size):
                batch_users = test_users[i:i+batch_size]
                
                # 获取推荐
                user_embs = model.get_user_embedding(torch.tensor(batch_users, device=device))
                scores, recommended_items = model.search_items(user_embs, k)
                
                # 计算指标
                for j, user_id in enumerate(batch_users):
                    # 获取该用户的真实物品
                    user_true_items = set(
                        test_data[test_data['userId'] == user_id]['movieId'].values
                    )
                    
                    if len(user_true_items) == 0:
                        continue
                    
                    # 推荐物品
                    user_recommended = set(recommended_items[j])
                    
                    # 计算指标
                    hits = len(user_recommended & user_true_items)
                    precision = hits / k
                    recall = hits / len(user_true_items)
                    hit_rate = 1.0 if hits > 0 else 0.0
                    
                    precision_scores.append(precision)
                    recall_scores.append(recall)
                    hit_rates.append(hit_rate)
            
            # 计算平均指标
            results[f'Precision@{k}'] = np.mean(precision_scores) if precision_scores else 0
            results[f'Recall@{k}'] = np.mean(recall_scores) if recall_scores else 0
            results[f'Hit_Rate@{k}'] = np.mean(hit_rates) if hit_rates else 0
            
            print(f"Precision@{k}: {results[f'Precision@{k}']:.4f}")
            print(f"Recall@{k}: {results[f'Recall@{k}']:.4f}")
            print(f"Hit_Rate@{k}: {results[f'Hit_Rate@{k}']:.4f}")
    
    return results

def test_single_users(model, test_data, all_items_features, device, 
                     user_ids=[0, 1, 2, 3, 4], k=20):
    """
    测试单个用户的推荐结果
    """
    print("单个用户推荐测试")
    print("=" * 50)
    
    model.eval()
    
    with torch.no_grad():
        for user_id in user_ids:
            # 检查用户是否在测试集中
            if user_id not in test_data['userId'].values:
                print(f"用户 {user_id} 不在测试集中，跳过")
                continue
            
            # 获取推荐
            user_emb = model.get_user_embedding(torch.tensor([user_id], device=device))
            scores, recommended_items = model.search_items(user_emb, k)
            
            # 获取真实物品
            user_true_items = set(
                test_data[test_data['userId'] == user_id]['movieId'].values
            )
            
            # 计算命中
            recommended_set = set(recommended_items[0])
            hit_items = recommended_set & user_true_items
            
            print(f"\n用户 {user_id}:")
            print(f"  推荐物品: {list(recommended_items[0])[:10]}...")
            print(f"  真实物品: {list(user_true_items)[:10]}...")
            print(f"  命中物品: {list(hit_items)}")
            print(f"  精确率: {len(hit_items) / k:.4f}")
            print(f"  召回率: {len(hit_items) / len(user_true_items):.4f}")

# 使用示例（在notebook中运行）:
"""
# 1. 首先确保索引已构建
all_movie_ids = pd.concat([train_data['movieId'], test_data['movieId']]).unique()
all_items_features = movies[movies['movieId'].isin(all_movie_ids)].copy()

# 2. 执行全面评估
results = evaluate_model_in_notebook(model, test_data, all_items_features, device)

# 3. 测试单个用户
test_single_users(model, test_data, all_items_features, device, user_ids=[0, 1, 2, 3, 4])

# 4. 快速评估（只计算K=10和K=20）
quick_results = evaluate_model_in_notebook(model, test_data, all_items_features, device, k_list=[10, 20])
"""
