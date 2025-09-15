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
            hit_rates = []
            
            # 批量处理用户
            batch_size = 100
            for i in range(0, len(test_users), batch_size):
                batch_users = test_users[i:i+batch_size]
                
                # 获取推荐
                scores, recommended_items = model.recommend(
                    batch_users, all_items_features, k=k, device=device
                )
                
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
                    hit_rate = 1.0 if hits > 0 else 0.0
                    
                    precision_scores.append(precision)
                    hit_rates.append(hit_rate)
            
            # 计算平均指标
            results[f'Precision@{k}'] = np.mean(precision_scores) if precision_scores else 0
            results[f'Hit_Rate@{k}'] = np.mean(hit_rates) if hit_rates else 0
            
            print(f"Precision@{k}: {results[f'Precision@{k}']:.4f}")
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
            scores, recommended_items = model.recommend(
                [user_id], all_items_features, k=k, device=device
            )
            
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
            print(f"  Hit Rate: {1.0 if len(hit_items) > 0 else 0.0:.4f}")

def evaluate_recall_rerank_pipeline(recall_model, rerank_model, test_data, all_items_features, 
                                   device, recall_k=100, final_k_list=[5, 10, 20, 50]):
    """
    整体评估函数：先召回后重排的完整流程
    
    Args:
        recall_model: 召回模型（如TwoTower）
        rerank_model: 重排模型（如DeepFM, BiasSVD等）
        test_data: 测试数据
        all_items_features: 所有物品特征
        device: 设备
        recall_k: 召回阶段返回的候选物品数量
        final_k_list: 最终评估的K值列表
    
    Returns:
        dict: 包含各项指标的字典
    """
    print("开始整体评估：召回 + 重排")
    print("=" * 60)
    
    recall_model.eval()
    rerank_model.eval()
    
    # 确保召回模型的索引已构建
    if not recall_model.item_retriever.is_built:
        print("构建召回模型物品索引...")
        recall_model.build_item_index(all_items_features, device, batch_size=1024)
    
    results = {}
    test_users = test_data['userId'].unique()
    
    print(f"评估用户数: {len(test_users)}")
    print(f"召回候选数: {recall_k}")
    print(f"最终评估K值: {final_k_list}")
    
    with torch.no_grad():
        # 预计算所有用户的召回结果
        print(f"\n预计算所有用户的召回结果...")
        all_recalled_items = {}
        all_recall_scores = {}
        
        batch_size = 100
        total_batches = (len(test_users) + batch_size - 1) // batch_size
        
        for batch_idx, i in enumerate(range(0, len(test_users), batch_size)):
            if batch_idx % 10 == 0:
                print(f"  预计算批次 {batch_idx + 1}/{total_batches}")
            
            batch_users = test_users[i:i+batch_size]
            recall_scores_batch, recalled_items = recall_model.recommend(
                batch_users, all_items_features, k=recall_k, device=device
            )
            
            for j, user_id in enumerate(batch_users):
                all_recalled_items[user_id] = recalled_items[j]
                all_recall_scores[user_id] = recall_scores_batch[j] if j < len(recall_scores_batch) else [0.0] * len(recalled_items[j])
        
        # 为每个final_k进行完整的评估流程
        for final_k in final_k_list:
            print(f"\n评估K={final_k}...")
            print("=" * 30)
            
            # 1. 计算召回阶段的指标（基于召回结果，取前final_k个）
            print(f"计算召回指标（Hit_Rate@{final_k}）...")
            hit_rates = []
            
            for user_id in test_users:
                # 获取该用户的真实物品
                user_true_items = set(
                    test_data[test_data['userId'] == user_id]['movieId'].values
                )
                
                if len(user_true_items) == 0:
                    continue
                
                # 召回结果（取前final_k个用于计算召回指标）
                user_recalled_items = all_recalled_items[user_id][:final_k]
                
                if len(user_recalled_items) == 0:
                    continue
                
                # 计算Hit_Rate（基于召回结果的前final_k个）
                recalled_hits = len(set(user_recalled_items) & user_true_items)
                hit_rate = 1.0 if recalled_hits > 0 else 0.0
                
                hit_rates.append(hit_rate)
            
            # 计算平均召回指标
            results[f'Hit_Rate@{final_k}'] = np.mean(hit_rates) if hit_rates else 0
            
            print(f"Hit_Rate@{final_k}: {results[f'Hit_Rate@{final_k}']:.4f}")
            
            # 2. 计算重排阶段的指标（Precision和NDCG）
            print(f"计算重排指标（Precision@{final_k}, NDCG@{final_k}）...")
            precision_scores = []
            ndcg_scores = []
            
            # 批量处理用户 - 计算重排指标
            batch_size = 50  # 重排阶段使用较小的批次
            total_batches = (len(test_users) + batch_size - 1) // batch_size
            
            for batch_idx, i in enumerate(range(0, len(test_users), batch_size)):
                if batch_idx % 10 == 0:  # 每10个批次显示一次进度
                    print(f"  处理批次 {batch_idx + 1}/{total_batches}")
                
                batch_users = test_users[i:i+batch_size]
                
                # 第二阶段：重排
                reranked_items = []
                reranked_scores = []
                
                for j, user_id in enumerate(batch_users):
                    user_id_tensor = torch.tensor([user_id], device=device)
                    recalled_items_j = all_recalled_items[user_id]  # 使用预计算的召回结果
                    
                    if len(recalled_items_j) == 0:
                        reranked_items.append([])
                        reranked_scores.append([])
                        continue
                    
                    # 为召回的物品创建特征
                    item_ids_tensor = torch.tensor(recalled_items_j, device=device)
                    
                    # 获取用户和物品的交互特征（这里简化处理，实际可能需要更复杂的特征工程）
                    user_features = user_id_tensor.repeat(len(recalled_items_j))
                    item_features = item_ids_tensor
                    
                    # 使用重排模型预测评分
                    try:
                        if hasattr(rerank_model, 'forward'):
                            # 对于BiasSVD等模型，需要确保输入格式正确
                            if len(user_features) != len(item_features):
                                raise ValueError(f"用户特征和物品特征长度不匹配: {len(user_features)} vs {len(item_features)}")
                            
                            rerank_scores_j = rerank_model(user_features, item_features)
                            
                            # 确保输出是1D张量
                            if rerank_scores_j.dim() > 1:
                                rerank_scores_j = rerank_scores_j.squeeze()
                        else:
                            # 对于其他模型，可能需要不同的输入格式
                            rerank_scores_j = rerank_model(user_features, item_features)
                        
                        # 按重排分数排序
                        sorted_indices = torch.argsort(rerank_scores_j, descending=True)
                        reranked_items_j = [recalled_items_j[idx] for idx in sorted_indices]
                        reranked_scores_j = rerank_scores_j[sorted_indices].cpu().numpy()
                        
                    except Exception as e:
                        print(f"重排阶段出错: {e}")
                        # 如果重排失败，使用召回结果
                        reranked_items_j = recalled_items_j
                        reranked_scores_j = all_recall_scores[user_id]
                    
                    reranked_items.append(reranked_items_j)
                    reranked_scores.append(reranked_scores_j)
                
                # 计算Precision和NDCG指标
                for j, user_id in enumerate(batch_users):
                    # 获取该用户的真实物品
                    user_true_items = set(
                        test_data[test_data['userId'] == user_id]['movieId'].values
                    )
                    
                    if len(user_true_items) == 0:
                        continue
                    
                    # 重排结果（用于计算Precision和NDCG）
                    user_reranked_items = reranked_items[j]
                    user_reranked_scores = reranked_scores[j]
                    
                    if len(user_reranked_items) == 0:
                        continue
                    
                    # 计算Precision和NDCG（基于重排结果，取前final_k个）
                    final_items = user_reranked_items[:final_k]
                    final_scores = user_reranked_scores[:final_k] if len(user_reranked_scores) >= final_k else user_reranked_scores
                    
                    final_hits = len(set(final_items) & user_true_items)
                    precision = final_hits / len(final_items) if len(final_items) > 0 else 0.0
                    
                    # 计算NDCG
                    ndcg = calculate_ndcg(final_items, user_true_items, final_scores)
                    
                    precision_scores.append(precision)
                    ndcg_scores.append(ndcg)
            
            # 计算平均指标
            results[f'Precision@{final_k}'] = np.mean(precision_scores) if precision_scores else 0
            results[f'NDCG@{final_k}'] = np.mean(ndcg_scores) if ndcg_scores else 0
            
            print(f"Precision@{final_k}: {results[f'Precision@{final_k}']:.4f}")
            print(f"NDCG@{final_k}: {results[f'NDCG@{final_k}']:.4f}")
    
    return results

def calculate_ndcg(recommended_items, true_items, scores):
    """
    计算NDCG指标
    
    Args:
        recommended_items: 推荐物品列表
        true_items: 真实物品集合
        scores: 推荐分数列表
    
    Returns:
        float: NDCG值
    """
    if len(recommended_items) == 0 or len(true_items) == 0:
        return 0.0
    
    # 计算DCG
    dcg = 0.0
    for i, item in enumerate(recommended_items):
        if item in true_items:
            dcg += 1.0 / np.log2(i + 2)  # i+2因为log2(1)=0
    
    # 计算IDCG（理想DCG）
    idcg = 0.0
    for i in range(min(len(true_items), len(recommended_items))):
        idcg += 1.0 / np.log2(i + 2)
    
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_recall_only(recall_model, test_data, all_items_features, device, k_list=[5, 10, 20, 50, 100]):
    """
    只评估召回模型的性能，为每个k值计算Hit Rate和Precision
    
    Args:
        recall_model: 召回模型（如TwoTower）
        test_data: 测试数据
        all_items_features: 所有物品特征
        device: 设备
        k_list: 要评估的K值列表
    
    Returns:
        dict: 包含各项指标的字典
    """
    print("开始召回模型评估...")
    print("=" * 50)
    
    recall_model.eval()
    
    # 确保召回模型的索引已构建
    if not recall_model.item_retriever.is_built:
        print("构建召回模型物品索引...")
        recall_model.build_item_index(all_items_features, device, batch_size=1024)
    
    results = {}
    test_users = test_data['userId'].unique()
    
    print(f"评估用户数: {len(test_users)}")
    print(f"评估K值: {k_list}")
    
    with torch.no_grad():
        for k in k_list:
            print(f"\n评估 K={k}...")
            
            precision_scores = []
            hit_rates = []
            
            # 批量处理用户
            batch_size = 100
            for i in range(0, len(test_users), batch_size):
                batch_users = test_users[i:i+batch_size]
                
                # 获取推荐 - 使用正确的recommend方法签名
                scores, recommended_items = recall_model.recommend(
                    batch_users, all_items_features, k=k, device=device
                )
                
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
                    hit_rate = 1.0 if hits > 0 else 0.0
                    
                    precision_scores.append(precision)
                    hit_rates.append(hit_rate)
            
            # 计算平均指标
            results[f'Precision@{k}'] = np.mean(precision_scores) if precision_scores else 0
            results[f'Hit_Rate@{k}'] = np.mean(hit_rates) if hit_rates else 0
            
            print(f"Precision@{k}: {results[f'Precision@{k}']:.4f}")
            print(f"Hit_Rate@{k}: {results[f'Hit_Rate@{k}']:.4f}")
    
    return results

def test_recall_rerank_single_users(recall_model, rerank_model, test_data, all_items_features, 
                                   device, user_ids=[0, 1, 2, 3, 4], recall_k=50, final_k=10):
    """
    测试单个用户的召回+重排结果
    """
    print("单个用户召回+重排测试")
    print("=" * 50)
    
    recall_model.eval()
    rerank_model.eval()
    
    with torch.no_grad():
        for user_id in user_ids:
            # 检查用户是否在测试集中
            if user_id not in test_data['userId'].values:
                print(f"用户 {user_id} 不在测试集中，跳过")
                continue
            
            # 第一阶段：召回
            recall_scores, recalled_items = recall_model.recommend(
                [user_id], all_items_features, k=recall_k, device=device
            )
            
            # 第二阶段：重排
            user_id_tensor = torch.tensor([user_id], device=device)
            item_ids_tensor = torch.tensor(recalled_items[0], device=device)
            
            try:
                if hasattr(rerank_model, 'forward'):
                    rerank_scores = rerank_model(user_id_tensor.repeat(len(recalled_items[0])), item_ids_tensor)
                    sorted_indices = torch.argsort(rerank_scores, descending=True)
                    reranked_items = [recalled_items[0][idx] for idx in sorted_indices]
                    reranked_scores = rerank_scores[sorted_indices].cpu().numpy()
                else:
                    reranked_items = recalled_items[0]
                    reranked_scores = recall_scores[0]
            except Exception as e:
                print(f"重排阶段出错: {e}")
                reranked_items = recalled_items[0]
                reranked_scores = recall_scores[0]
            
            # 获取真实物品
            user_true_items = set(
                test_data[test_data['userId'] == user_id]['movieId'].values
            )
            
            # 计算召回阶段的命中（用于Recall和Hit_Rate）
            recalled_set = set(recalled_items[0])
            recalled_hit_items = recalled_set & user_true_items
            
            # 计算重排阶段的命中（用于Precision）
            final_items = reranked_items[:final_k]
            final_set = set(final_items)
            final_hit_items = final_set & user_true_items
            
            print(f"\n用户 {user_id}:")
            print(f"  召回物品数: {len(recalled_items[0])}")
            print(f"  召回命中数: {len(recalled_hit_items)}")
            print(f"  召回Hit Rate: {1.0 if len(recalled_hit_items) > 0 else 0.0:.4f}")
            print(f"  最终推荐: {final_items}")
            print(f"  最终命中数: {len(final_hit_items)}")
            print(f"  精确率: {len(final_hit_items) / final_k:.4f}")
            print(f"  真实物品: {list(user_true_items)[:10]}...")

# 使用示例（在notebook中运行）:
"""
# 1. 首先确保索引已构建
all_movie_ids = pd.concat([train_data['movieId'], test_data['movieId']]).unique()
all_items_features = movies[movies['movieId'].isin(all_movie_ids)].copy()

# 2. 执行召回+重排整体评估
results = evaluate_recall_rerank_pipeline(
    recall_model=two_tower_model,  # 召回模型
    rerank_model=bias_svd_model,   # 重排模型
    test_data=test_data,
    all_items_features=all_items_features,
    device=device,
    recall_k=100,  # 召回100个候选
    final_k_list=[5, 10, 20, 50]  # 最终评估的K值
)

# 3. 测试单个用户
test_recall_rerank_single_users(
    recall_model=two_tower_model,
    rerank_model=bias_svd_model,
    test_data=test_data,
    all_items_features=all_items_features,
    device=device,
    user_ids=[0, 1, 2, 3, 4],
    recall_k=50,
    final_k=10
)

# 4. 快速评估（只计算K=10和K=20）
quick_results = evaluate_recall_rerank_pipeline(
    recall_model=two_tower_model,
    rerank_model=bias_svd_model,
    test_data=test_data,
    all_items_features=all_items_features,
    device=device,
    recall_k=50,
    final_k_list=[10, 20]
)
"""
