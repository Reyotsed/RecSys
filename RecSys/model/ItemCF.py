"""
ItemCF召回模型 - 基于物品协同过滤的简单召回
参考numpy/ItemCF.ipynb的实现
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from collections import defaultdict


class ItemCF:
    """ItemCF召回模型 - 简单的矩阵运算实现"""
    
    def __init__(self, k=10):
        """
        初始化ItemCF模型
        
        Args:
            k: 推荐物品数量
        """
        self.k = k
        self.item_similarity_matrix = None
        self.user_item_matrix = None
        self.user_avg_ratings = None
        self.item_ids = None
        
    def fit(self, train_data):
        """
        训练ItemCF模型（构建相似度矩阵）
        
        Args:
            train_data: 训练数据，包含userId, movieId, rating列
        """
        print("构建ItemCF相似度矩阵...")
        
        # 1. 创建用户-物品评分矩阵
        rating_matrix = train_data.pivot_table(
            index='userId', 
            columns='movieId', 
            values='rating', 
            fill_value=0
        )
        
        # 2. 计算用户平均评分
        self.user_avg_ratings = rating_matrix.mean(axis=1)
        
        # 3. 中心化评分（减去用户平均评分）
        rating_matrix_centered = rating_matrix.sub(self.user_avg_ratings, axis=0)
        rating_matrix_centered = rating_matrix_centered.fillna(0)
        
        # 4. 转置为物品-用户矩阵
        self.user_item_matrix = rating_matrix_centered.T
        
        # 5. 计算物品相似度矩阵（余弦相似度）
        item_ratings = self.user_item_matrix.values
        norms = np.linalg.norm(item_ratings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # 避免除零
        normalized_ratings = item_ratings / norms
        
        # 6. 计算相似度矩阵
        self.item_similarity_matrix = np.dot(normalized_ratings, normalized_ratings.T)
        self.item_ids = self.user_item_matrix.index.tolist()
        
        print(f"相似度矩阵构建完成，形状: {self.item_similarity_matrix.shape}")
        
    def recommend(self, user_id, k=None):
        """
        为用户推荐物品 - ItemCF召回的核心逻辑
        
        原理：
        1. 找到用户历史交互的物品
        2. 对每个候选物品，计算它与用户历史物品的相似度
        3. 用相似度加权用户历史评分，得到推荐分数
        4. 按分数排序推荐top-k物品
        
        Args:
            user_id: 用户ID
            k: 推荐物品数量，默认使用初始化时的k
            
        Returns:
            recommended_items: 推荐的物品ID列表
        """
        if k is None:
            k = self.k
            
        if self.item_similarity_matrix is None:
            raise ValueError("请先调用fit方法训练模型")
        
        # 1. 获取用户历史交互物品
        if user_id in self.user_item_matrix.columns:
            user_ratings = self.user_item_matrix[user_id]
            interacted_items = user_ratings[user_ratings != 0].index.tolist()
        else:
            interacted_items = []
        
        if not interacted_items:
            # 如果用户没有历史交互，返回热门物品
            return self._get_popular_items(k)
        
        # 2. 对每个候选物品计算推荐分数
        item_scores = {}
        for item_id in self.item_ids:
            if item_id in interacted_items:
                continue  # 跳过已交互的物品
            
            # 3. 计算该物品与用户历史物品的相似度加权评分
            score = 0.0
            total_similarity = 0.0
            
            for interacted_item in interacted_items:
                if interacted_item in self.item_ids:
                    # 获取相似度
                    item_idx = self.item_ids.index(item_id)
                    interacted_idx = self.item_ids.index(interacted_item)
                    similarity = self.item_similarity_matrix[item_idx, interacted_idx]
                    
                    if similarity > 0:  # 只考虑正相似度
                        # 用相似度加权用户历史评分
                        user_rating = user_ratings[interacted_item]
                        score += similarity * user_rating
                        total_similarity += abs(similarity)
            
            # 4. 归一化得到最终推荐分数
            if total_similarity > 0:
                item_scores[item_id] = score / total_similarity
        
        # 5. 按分数排序并返回top-k
        sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
        recommended_items = [item_id for item_id, _ in sorted_items[:k]]
        
        # 如果推荐物品不足k个，用热门物品填充
        if len(recommended_items) < k:
            remaining = k - len(recommended_items)
            popular_items = self._get_popular_items(remaining)
            recommended_items.extend(popular_items)
        
        return recommended_items
    
    def _get_popular_items(self, k):
        """获取热门物品"""
        # 计算物品被评分的次数
        item_counts = (self.user_item_matrix != 0).sum(axis=1)
        popular_items = item_counts.nlargest(k).index.tolist()
        return popular_items
    
    def validate(self, test_data, k=None):
        """
        验证模型性能
        
        Args:
            test_data: 测试数据
            k: 推荐物品数量
            
        Returns:
            recall: 召回率
        """
        if k is None:
            k = self.k
            
        total_recall = 0.0
        total_users = 0
        
        # 按用户分组测试数据
        test_user_items = defaultdict(set)
        for _, row in test_data.iterrows():
            user_id = row['userId']
            item_id = row['movieId']
            test_user_items[user_id].add(item_id)
        
        for user_id, true_items in test_user_items.items():
            if not true_items:
                continue
                
            # 获取推荐物品
            recommended_items = self.recommend(user_id, k)
            recommended_set = set(recommended_items)
            
            # 计算召回率
            hits = len(true_items & recommended_set)
            recall = hits / len(true_items)
            total_recall += recall
            total_users += 1
        
        return total_recall / total_users if total_users > 0 else 0
    
    def get_similar_items(self, item_id, k=10):
        """
        获取与指定物品最相似的物品
        
        Args:
            item_id: 物品ID
            k: 返回相似物品数量
            
        Returns:
            similar_items: 相似物品列表
        """
        if self.item_similarity_matrix is None:
            raise ValueError("请先调用fit方法训练模型")
        
        if item_id not in self.item_ids:
            return []
        
        item_idx = self.item_ids.index(item_id)
        similarities = self.item_similarity_matrix[item_idx]
        
        # 获取最相似的物品（排除自己）
        similar_indices = np.argsort(similarities)[::-1][1:k+1]
        similar_items = [self.item_ids[i] for i in similar_indices if similarities[i] > 0]
        
        return similar_items


# 使用示例
def train_itemcf_simple():
    """简单的ItemCF训练示例"""
    import pandas as pd
    from RecSys.utils.recommendation_utils import load_ml1m_data
    
    # 加载数据
    ratings, movies, users = load_ml1m_data(data_path='../../data/ml-1m/')
    
    # 分割数据
    train_data = ratings.sample(frac=0.8, random_state=42)
    test_data = ratings.drop(train_data.index)
    
    # 创建和训练模型
    itemcf = ItemCF(k=10)
    itemcf.fit(train_data)
    
    # 验证
    recall = itemcf.validate(test_data, k=10)
    print(f"ItemCF召回率@10: {recall:.4f}")
    
    # 单个用户推荐
    user_id = 1
    recommendations = itemcf.recommend(user_id, k=10)
    print(f"用户{user_id}的推荐: {recommendations}")
    
    return itemcf


if __name__ == "__main__":
    print("ItemCF召回模型 - 简单矩阵运算实现")
    print("=" * 50)
    
    # 运行示例
    model = train_itemcf_simple()
    
    print("\n模型特点:")
    print("1. 基于物品相似度矩阵")
    print("2. 余弦相似度计算")
    print("3. 简单高效的推荐")
    print("4. 无需深度学习框架")