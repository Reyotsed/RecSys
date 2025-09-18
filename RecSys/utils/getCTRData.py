"""
CTR数据预处理模块
从CTR_main.ipynb中抽离的数据处理逻辑
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import time
from recommendation_utils import load_ml1m_data, load_ml100k_data, load_ml25m_data, ultra_fast_genre_processing


def process_ctr_data(dataset_name='ml-1m', data_path='../../data/', 
                    train_ratio=0.8, random_state=42, 
                    min_rating_threshold=4, sort_by_time=True):
    """
    处理CTR数据的主要函数
    
    Args:
        dataset_name (str): 数据集名称 ('ml-1m', 'ml-100k', 'ml-25m')
        data_path (str): 数据路径
        train_ratio (float): 训练集比例
        random_state (int): 随机种子
        min_rating_threshold (int): 正样本评分阈值
        sort_by_time (bool): 是否按时间排序
    
    Returns:
        dict: 包含处理后的数据和元信息的字典
    """
    print("开始CTR数据预处理...")
    start_time = time.time()
    
    # 1. 加载原始数据
    print(f"加载{dataset_name}数据集...")
    if dataset_name == 'ml-1m':
        ratings, movies, users = load_ml1m_data(data_path=data_path + 'ml-1m/')
    elif dataset_name == 'ml-100k':
        ratings, movies, users = load_ml100k_data(data_path=data_path + 'ml-100k/')
    elif dataset_name == 'ml-25m':
        ratings, movies, tags, links = load_ml25m_data(data_path=data_path + 'ml-25m/')
        users = None  # ml-25m没有用户信息
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    print(f"原始数据形状:")
    print(f"评分数据: {ratings.shape}")
    print(f"电影数据: {movies.shape}")
    if users is not None:
        print(f"用户数据: {users.shape}")
    
    # 2. 生成CTR标签
    print(f"\n生成CTR标签 (评分>={min_rating_threshold}为正样本)...")
    ratings['label'] = (ratings['rating'] >= min_rating_threshold).astype(int)
    
    # 显示标签分布
    label_counts = ratings['label'].value_counts()
    print(f"正样本数量: {label_counts[1]}")
    print(f"负样本数量: {label_counts[0]}")
    print(f"正样本比例: {label_counts[1] / len(ratings):.4f}")
    
    # 3. 处理电影类型特征
    print(f"\n处理电影类型特征...")
    movies_processed, movie_genres_map = ultra_fast_genre_processing(movies)
    num_genres = len(movie_genres_map) + 1  # +1 是为 padding 的 0
    
    # 4. 合并评分和电影特征
    print(f"合并评分和电影特征...")
    ratings_with_features = ratings.merge(
        movies_processed[['movieId', 'genres']], 
        on='movieId', 
        how='inner'  # 使用 inner join, 确保所有评分都有对应的电影特征
    )
    
    print(f"合并后数据形状: {ratings_with_features.shape}")
    
    # 5. ID重新编码
    print(f"\n开始对用户和物品ID进行重新编码...")
    
    # 获取所有唯一的 user 和 movie ID
    unique_user_ids = ratings_with_features['userId'].unique()
    unique_movie_ids = ratings_with_features['movieId'].unique()
    
    # 创建从原始ID到新ID (0-based) 的映射字典
    user_id_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_user_ids)}
    item_id_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_movie_ids)}
    
    # 将映射应用到 DataFrame
    ratings_with_features['userId'] = ratings_with_features['userId'].map(user_id_mapping)
    ratings_with_features['movieId'] = ratings_with_features['movieId'].map(item_id_mapping)
    
    # 定义模型的用户数和物品数
    num_users = len(user_id_mapping)
    num_items = len(item_id_mapping)
    
    print(f"重新编码完成。用户数: {num_users}, 物品数: {num_items}")



    # 为每个用户添加历史记录
    print(f"\n为每个用户添加历史记录...")
    
    # 确保数据按时间排序（时间戳从小到大）
    ratings_with_features = ratings_with_features.sort_values(['userId', 'timestamp'])
    
    # 为每条记录添加该时间点之前的历史记录
    def get_user_history(group):
        """为每个用户组生成历史记录"""
        group = group.copy()
        history_sequences = []
        
        for i in range(len(group)):
            # 获取当前时间点之前该用户的所有电影ID
            history_movies = group.iloc[:i]['movieId'].tolist()
            history_sequences.append(history_movies)
        
        group['history_sequence'] = history_sequences
        return group
    
    # 按用户分组并应用历史记录生成函数
    ratings_with_features = ratings_with_features.groupby('userId').apply(get_user_history).reset_index(drop=True)
    
    print(f"历史记录添加完成。")
    

    # 6. 分割训练集和测试集
    print(f"\n分割训练集和测试集 (训练集比例: {train_ratio})...")
    
    if sort_by_time and 'timestamp' in ratings_with_features.columns:
        # 按时间排序
        ratings_with_features = ratings_with_features.sort_values(by='timestamp', ascending=False)
        print("已按时间排序")
    
    train_data = ratings_with_features.sample(frac=train_ratio, random_state=random_state)
    test_data = ratings_with_features.drop(train_data.index)
    
    print(f"训练集大小: {len(train_data)}")
    print(f"测试集大小: {len(test_data)}")
    
    # 7. 创建 all_items_features DataFrame
    print(f"\n创建物品特征DataFrame...")
    all_items_df_raw = movies_processed[movies_processed['movieId'].isin(item_id_mapping.keys())].copy()
    all_items_df_raw['movieId'] = all_items_df_raw['movieId'].map(item_id_mapping)
    all_items_features = all_items_df_raw.set_index('movieId').sort_index()
    
    # 验证 all_items_features 的正确性
    assert len(all_items_features) == num_items
    assert all(all_items_features.index == range(num_items))
    print("物品特征DataFrame创建完成并通过验证")
    
    # 8. 创建 test_user_item_map (用于验证)
    print(f"创建测试集用户-物品映射...")
    test_user_item_map = defaultdict(set)
    for user, item in zip(test_data['userId'], test_data['movieId']):
        test_user_item_map[user].add(item)
    
    # 9. 创建正样本训练数据（用于某些模型）
    train_data_positive = train_data[train_data['label'] == 1].copy()
    
    print(f"\n数据预处理完成！总耗时: {time.time() - start_time:.2f}秒")
    
    # 10. 返回结果
    result = {
        'train_data': train_data,
        'test_data': test_data,
        'train_data_positive': train_data_positive,
        'all_items_features': all_items_features,
        'test_user_item_map': test_user_item_map,
        'movies_processed': movies_processed,
        'movie_genres_map': movie_genres_map,
        'user_id_mapping': user_id_mapping,
        'item_id_mapping': item_id_mapping,
        'num_users': num_users,
        'num_items': num_items,
        'num_genres': num_genres,
        'dataset_name': dataset_name,
        'min_rating_threshold': min_rating_threshold
    }
    
    # 打印最终统计信息
    print(f"\n=== 最终数据统计 ===")
    print(f"数据集: {dataset_name}")
    print(f"用户数: {num_users}")
    print(f"物品数: {num_items}")
    print(f"类型数: {num_genres}")
    print(f"训练集样本数: {len(train_data)}")
    print(f"测试集样本数: {len(test_data)}")
    print(f"正样本训练数据: {len(train_data_positive)}")
    print(f"正样本比例: {train_data['label'].mean():.4f}")
    
    return result


def get_data_summary(data_dict):
    """
    获取数据摘要信息
    
    Args:
        data_dict (dict): process_ctr_data返回的数据字典
    
    Returns:
        dict: 数据摘要信息
    """
    train_data = data_dict['train_data']
    test_data = data_dict['test_data']
    
    summary = {
        'dataset_name': data_dict['dataset_name'],
        'num_users': data_dict['num_users'],
        'num_items': data_dict['num_items'],
        'num_genres': data_dict['num_genres'],
        'train_samples': len(train_data),
        'test_samples': len(test_data),
        'positive_ratio': train_data['label'].mean(),
        'train_positive_samples': len(data_dict['train_data_positive']),
        'sparsity': 1 - len(train_data) / (data_dict['num_users'] * data_dict['num_items'])
    }
    
    return summary


def print_data_info(data_dict):
    """
    打印数据信息
    
    Args:
        data_dict (dict): process_ctr_data返回的数据字典
    """
    print("\n=== 数据信息 ===")
    summary = get_data_summary(data_dict)
    
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    print(f"\n训练集前5行:")
    print(data_dict['train_data'].head())
    
    print(f"\n物品特征前5行:")
    print(data_dict['all_items_features'].head())


# 示例使用
if __name__ == "__main__":
    # 处理ML-1M数据集
    data = process_ctr_data(
        dataset_name='ml-1m',
        data_path='../../data/',
        train_ratio=0.8,
        random_state=42,
        min_rating_threshold=4
    )
    
    # 打印数据信息
    print_data_info(data)
