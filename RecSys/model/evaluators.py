import torch
import numpy as np
from typing import Dict, List, Union, Tuple

class RecallEvaluator:
    """召回率评估器"""
    
    def __init__(self, model, device=None):
        """
        初始化评估器
        
        Args:
            model: 推荐模型（需要有get_user_embedding和search_items方法）
            device: 计算设备
        """
        self.model = model
        self.device = device or next(model.parameters()).device
        
    def evaluate_recall(self, test_data, k_list=[5, 10, 20], batch_size=100):
        """
        评估召回率
        
        Args:
            test_data: 测试数据
            k_list: 评估的K值列表
            batch_size: 批量处理大小
            
        Returns:
            各K值下的召回率
        """
        self.model.eval()
        recall_scores = {}
        
        # 确保模型已构建索引
        if hasattr(self.model, 'item_retriever') and not self.model.item_retriever.is_built:
            self.model.build_item_index(self.device, batch_size)
        
        with torch.no_grad():
            test_users = test_data['userId'].unique()
            
            for k in k_list:
                recall_sum = 0
                total_users = 0
                
                # 批量处理用户
                for i in range(0, len(test_users), batch_size):
                    batch_users = test_users[i:i+batch_size]
                    user_embs = self.model.get_user_embedding(torch.tensor(batch_users, device=self.device))
                    scores, top_k_indices = self.model.search_items(user_embs, k)
                    
                    # 对每个用户计算召回率
                    for j, user_id in enumerate(batch_users):
                        user_items = test_data[test_data['userId'] == user_id]['movieId'].values
                        if len(user_items) == 0:
                            continue
                        
                        top_k_items = top_k_indices[j]
                        hit_count = len(set(user_items) & set(top_k_items))
                        recall = hit_count / len(user_items)
                        
                        recall_sum += recall
                        total_users += 1
                
                recall_scores[f'recall@{k}'] = recall_sum / total_users if total_users > 0 else 0
        
        return recall_scores

class PrecisionEvaluator:
    """精确率评估器"""
    
    def __init__(self, model, device=None):
        self.model = model
        self.device = device or next(model.parameters()).device
        
    def evaluate_precision(self, test_data, k_list=[5, 10, 20], batch_size=100):
        """
        评估精确率
        
        Args:
            test_data: 测试数据
            k_list: 评估的K值列表
            batch_size: 批量处理大小
            
        Returns:
            各K值下的精确率
        """
        self.model.eval()
        precision_scores = {}
        
        if hasattr(self.model, 'item_retriever') and not self.model.item_retriever.is_built:
            self.model.build_item_index(self.device, batch_size)
        
        with torch.no_grad():
            test_users = test_data['userId'].unique()
            
            for k in k_list:
                precision_sum = 0
                total_users = 0
                
                for i in range(0, len(test_users), batch_size):
                    batch_users = test_users[i:i+batch_size]
                    user_embs = self.model.get_user_embedding(torch.tensor(batch_users, device=self.device))
                    scores, top_k_indices = self.model.search_items(user_embs, k)
                    
                    for j, user_id in enumerate(batch_users):
                        user_items = test_data[test_data['userId'] == user_id]['movieId'].values
                        if len(user_items) == 0:
                            continue
                        
                        top_k_items = top_k_indices[j]
                        hit_count = len(set(user_items) & set(top_k_items))
                        precision = hit_count / k
                        
                        precision_sum += precision
                        total_users += 1
                
                precision_scores[f'precision@{k}'] = precision_sum / total_users if total_users > 0 else 0
        
        return precision_scores

class NDCGEvaluator:
    """NDCG评估器"""
    
    def __init__(self, model, device=None):
        self.model = model
        self.device = device or next(model.parameters()).device
        
    def evaluate_ndcg(self, test_data, k_list=[5, 10, 20], batch_size=100):
        """
        评估NDCG
        
        Args:
            test_data: 测试数据
            k_list: 评估的K值列表
            batch_size: 批量处理大小
            
        Returns:
            各K值下的NDCG
        """
        self.model.eval()
        ndcg_scores = {}
        
        if hasattr(self.model, 'item_retriever') and not self.model.item_retriever.is_built:
            self.model.build_item_index(self.device, batch_size)
        
        with torch.no_grad():
            test_users = test_data['userId'].unique()
            
            for k in k_list:
                ndcg_sum = 0
                total_users = 0
                
                for i in range(0, len(test_users), batch_size):
                    batch_users = test_users[i:i+batch_size]
                    user_embs = self.model.get_user_embedding(torch.tensor(batch_users, device=self.device))
                    scores, top_k_indices = self.model.search_items(user_embs, k)
                    
                    for j, user_id in enumerate(batch_users):
                        user_items = test_data[test_data['userId'] == user_id]['movieId'].values
                        if len(user_items) == 0:
                            continue
                        
                        top_k_items = top_k_indices[j]
                        ndcg = self._calculate_ndcg(user_items, top_k_items, k)
                        
                        ndcg_sum += ndcg
                        total_users += 1
                
                ndcg_scores[f'ndcg@{k}'] = ndcg_sum / total_users if total_users > 0 else 0
        
        return ndcg_scores
    
    def _calculate_ndcg(self, relevant_items, recommended_items, k):
        """计算单个用户的NDCG"""
        if len(relevant_items) == 0:
            return 0.0
        
        # 计算DCG
        dcg = 0.0
        for i, item in enumerate(recommended_items[:k]):
            if item in relevant_items:
                dcg += 1.0 / np.log2(i + 2)
        
        # 计算IDCG
        idcg = 0.0
        for i in range(min(len(relevant_items), k)):
            idcg += 1.0 / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0

class ComprehensiveEvaluator:
    """综合评估器"""
    
    def __init__(self, model, device=None):
        self.model = model
        self.device = device or next(model.parameters()).device
        
        # 初始化各种评估器
        self.recall_evaluator = RecallEvaluator(model, device)
        self.precision_evaluator = PrecisionEvaluator(model, device)
        self.ndcg_evaluator = NDCGEvaluator(model, device)
    
    def evaluate_all(self, test_data, k_list=[5, 10, 20], batch_size=100):
        """
        执行所有评估指标
        
        Args:
            test_data: 测试数据
            k_list: 评估的K值列表
            batch_size: 批量处理大小
            
        Returns:
            所有评估指标的字典
        """
        print("开始综合评估...")
        
        # 召回率
        print("评估召回率...")
        recall_scores = self.recall_evaluator.evaluate_recall(test_data, k_list, batch_size)
        
        # 精确率
        print("评估精确率...")
        precision_scores = self.precision_evaluator.evaluate_precision(test_data, k_list, batch_size)
        
        # NDCG
        print("评估NDCG...")
        ndcg_scores = self.ndcg_evaluator.evaluate_ndcg(test_data, k_list, batch_size)
        
        # 合并结果
        all_scores = {**recall_scores, **precision_scores, **ndcg_scores}
        
        print("评估完成！")
        return all_scores
    
    def print_results(self, scores):
        """打印评估结果"""
        print("\n" + "="*50)
        print("评估结果")
        print("="*50)
        
        for metric, value in scores.items():
            print(f"{metric}: {value:.4f}")
        
        print("="*50)
