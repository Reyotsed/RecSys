"""
推荐系统工具函数模块

本模块包含推荐系统开发中常用的工具函数，包括数据预处理、模型训练、结果可视化等。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def create_user_item_matrix(ratings, user_col='userId', item_col='movieId', rating_col='rating'):
    """
    创建用户-物品评分矩阵
    
    Args:
        ratings: 评分数据DataFrame
        user_col: 用户ID列名
        item_col: 物品ID列名
        rating_col: 评分列名
    
    Returns:
        user_item_matrix: 用户-物品评分矩阵
        user_encoder: 用户编码器
        item_encoder: 物品编码器
    """
    # 创建编码器
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    
    # 编码用户和物品ID
    ratings_encoded = ratings.copy()
    ratings_encoded[f'{user_col}_encoded'] = user_encoder.fit_transform(ratings[user_col])
    ratings_encoded[f'{item_col}_encoded'] = item_encoder.fit_transform(ratings[item_col])
    
    # 创建评分矩阵
    user_item_matrix = ratings_encoded.pivot_table(
        index=f'{user_col}_encoded',
        columns=f'{item_col}_encoded',
        values=rating_col,
        fill_value=0
    )
    
    return user_item_matrix, user_encoder, item_encoder


def filter_sparse_data(ratings, min_user_ratings=20, min_item_ratings=5):
    """
    过滤稀疏数据
    
    Args:
        ratings: 评分数据DataFrame
        min_user_ratings: 用户最小评分数
        min_item_ratings: 物品最小评分数
    
    Returns:
        filtered_ratings: 过滤后的评分数据
    """
    print(f"原始数据: {len(ratings)} 条评分")
    
    # 过滤用户
    user_counts = ratings['userId'].value_counts()
    valid_users = user_counts[user_counts >= min_user_ratings].index
    ratings = ratings[ratings['userId'].isin(valid_users)]
    print(f"过滤用户后: {len(ratings)} 条评分")
    
    # 过滤物品
    item_counts = ratings['movieId'].value_counts()
    valid_items = item_counts[item_counts >= min_item_ratings].index
    ratings = ratings[ratings['movieId'].isin(valid_items)]
    print(f"过滤物品后: {len(ratings)} 条评分")
    
    return ratings


def split_data_by_time(ratings, test_ratio=0.2, time_col='timestamp'):
    """
    按时间分割数据
    
    Args:
        ratings: 评分数据DataFrame
        test_ratio: 测试集比例
        time_col: 时间列名
    
    Returns:
        train_data: 训练集
        test_data: 测试集
    """
    # 按时间排序
    ratings_sorted = ratings.sort_values(time_col)
    
    # 计算分割点
    split_idx = int(len(ratings_sorted) * (1 - test_ratio))
    
    # 分割数据
    train_data = ratings_sorted.iloc[:split_idx]
    test_data = ratings_sorted.iloc[split_idx:]
    
    print(f"训练集大小: {len(train_data)}")
    print(f"测试集大小: {len(test_data)}")
    
    return train_data, test_data

def ultra_fast_genre_processing(df, separator='|'):
    """
    使用更高效的向量化方法处理电影类型
    
    Args:
        df: 包含genres列的DataFrame
        separator: 分隔符，默认为'|'，ML-100K数据集使用空格' '
    
    Returns:
        df: 处理后的DataFrame
        movie_genres_map: 类型映射字典
    """
    # 一次性获取所有唯一的类型
    all_genres_series = df['genres'].str.split(separator, expand=True).stack()
    unique_genres = all_genres_series.unique()
    movie_genres_map = {genre: idx + 1 for idx, genre in enumerate(unique_genres)}
    
    # 使用向量化操作转换类型 - 修复版本
    def fast_convert(genres_str):   
        # 检查是否为NaN值或空字符串
        if pd.isna(genres_str) or genres_str == '':
            return [0] * (len(movie_genres_map) + 1)
        genres_list = [movie_genres_map[genre] for genre in genres_str.split(separator)]
        genres_list.extend([0] * (len(movie_genres_map) + 1 - len(genres_list)))
        return genres_list
    df['genres'] = df['genres'].apply(fast_convert)
    return df, movie_genres_map

def load_ml25m_data(data_path='../data/ml-25m/'):
    """
    加载ML-25M数据集
    
    Args:
        data_path: 数据路径
    
    Returns:
        ratings, movies, tags, links: 各个数据表
    """
    print("正在加载ML-25M数据集...")
    
    # 加载评分数据 - 指定数据类型避免自动推断为float
    # 使用Int64类型可以处理NaN值，同时保持整数类型
    ratings = pd.read_csv(f'{data_path}ratings.csv', dtype={'userId': 'int64', 'movieId': 'Int64', 'rating': 'float64', 'timestamp': 'int64'})
    
    # 检查并处理缺失值
    nan_count = ratings['movieId'].isna().sum()
    if nan_count > 0:
        print(f"发现 {nan_count} 个movieId缺失值，将删除这些行")
        ratings = ratings.dropna(subset=['movieId'])
        # 转换回int64类型（现在没有NaN了）
        ratings['movieId'] = ratings['movieId'].astype('int64')
    
    print(f"评分数据形状: {ratings.shape}")
    
    # 加载电影数据
    movies = pd.read_csv(f'{data_path}movies.csv')
    print(f"电影数据形状: {movies.shape}")
    
    # 加载标签数据
    tags = pd.read_csv(f'{data_path}tags.csv')
    print(f"标签数据形状: {tags.shape}")
    
    # 加载链接数据
    links = pd.read_csv(f'{data_path}links.csv')
    print(f"链接数据形状: {links.shape}")
    
    return ratings, movies, tags, links


def create_features(ratings, movies, users=None, genre_separator='|'):
    """
    创建特征 - DeepFM风格的特征工程
    
    Args:
        ratings: 评分数据
        movies: 电影数据
        users: 用户数据（可选）
        genre_separator: 电影类型分隔符，默认为'|'，ML-100K使用空格' '
    
    Returns:
        data_with_features: 带特征的数据
    """
    # 合并电影信息
    data = ratings.merge(movies, on='movieId', how='left')
    
    # 如果提供了用户数据，则合并用户信息
    if users is not None:
        data = data.merge(users, on='userId', how='left')
    
    # 处理电影类型 - 转换为one-hot编码
    if 'genres' in data.columns:
        data['genres'] = data['genres'].fillna('(no genres listed)')
        genres_dummies = data['genres'].str.get_dummies(genre_separator)
        data = pd.concat([data, genres_dummies], axis=1)
        data = data.drop(columns=['genres'])
    
    # 处理电影标题 - 提取年份信息
    if 'title' in data.columns:
        data['movie_year'] = data['title'].str.extract(r'\((\d{4})\)')
        data['movie_year'] = pd.to_numeric(data['movie_year'], errors='coerce')
        data = data.drop(columns=['title'])
    
    # 处理时间特征
    if 'timestamp' in data.columns:
        data['timestamp'] = pd.to_datetime(data['timestamp'], unit='s')
        data['year'] = data['timestamp'].dt.year
        data['month'] = data['timestamp'].dt.month
        data['day_of_week'] = data['timestamp'].dt.dayofweek
        data = data.drop(columns=['timestamp'])
    
    return data


def prepare_deepfm_data(ratings, movies, users=None, categorical_features=None, 
                       target_threshold=3.0, test_size=0.2, random_state=42, genre_separator='|'):
    """
    准备DeepFM风格的数据
    
    Args:
        ratings: 评分数据
        movies: 电影数据
        users: 用户数据（可选）
        categorical_features: 需要编码的分类特征列表
        target_threshold: 二分类阈值
        test_size: 测试集比例
        random_state: 随机种子
        genre_separator: 电影类型分隔符，默认为'|'，ML-100K使用空格' '
    
    Returns:
        X_train, X_test, y_train, y_test: 训练和测试数据
        field_dims: 字段维度字典
        encoders: 编码器字典
        scaler: 特征缩放器
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    
    # 创建特征
    data = create_features(ratings, movies, users, genre_separator)
    
    # 默认分类特征
    if categorical_features is None:
        categorical_features = ['userId', 'movieId']
        if users is not None:
            categorical_features.extend(['gender', 'age'])
    
    # 只保留存在的分类特征
    categorical_features = [col for col in categorical_features if col in data.columns]
    
    # 对分类特征进行LabelEncoder编码
    encoders = {}
    for feature in categorical_features:
        le = LabelEncoder()
        data[feature] = le.fit_transform(data[feature])
        encoders[feature] = le
    
    # 创建二分类标签
    y = (data['rating'] >= target_threshold).astype(int)
    X = data.drop(columns=['rating'])
    
    # 计算字段维度（用于embedding）
    field_dims = {col: data[col].nunique() for col in data.columns if col != 'rating'}
    
    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # 特征缩放
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return (X_train_scaled, X_test_scaled, y_train, y_test, 
            field_dims, encoders, scaler)


def calculate_field_offsets(field_dims):
    """
    计算字段偏移量，用于DeepFM的embedding层
    
    Args:
        field_dims: 字段维度字典
    
    Returns:
        field_offsets: 字段偏移量数组
        total_features: 总特征数
    """
    field_offsets = []
    total_features = 0
    
    for field, dim in field_dims.items():
        field_offsets.append(total_features)
        total_features += dim
    
    return np.array(field_offsets), total_features


def get_embedding_indices(X, field_offsets):
    """
    获取embedding索引，用于DeepFM的embedding层
    
    Args:
        X: 特征矩阵
        field_offsets: 字段偏移量
    
    Returns:
        embedding_indices: embedding索引矩阵
    """
    embedding_indices = X.copy()
    for i, offset in enumerate(field_offsets):
        embedding_indices[:, i] += offset
    
    return embedding_indices.astype(int)


def load_ml100k_data(data_path='../data/ml-100k/'):
    """
    加载ML-100K数据集
    
    Args:
        data_path: 数据路径
    
    Returns:
        ratings, movies, users: 各个数据表
    """
    print("正在加载ML-100K数据集...")
    
    # 加载评分数据
    ratings = pd.read_csv(f'{data_path}ml-100k.inter', sep='\t',
                         names=['userId', 'movieId', 'rating', 'timestamp'])
    print(f"评分数据形状: {ratings.shape}")
    
    # 加载电影数据
    movies = pd.read_csv(f'{data_path}ml-100k.item', sep='\t',
                        names=['movieId', 'title', 'release_year', 'genres'])
    print(f"电影数据形状: {movies.shape}")
    
    # 加载用户数据
    users = pd.read_csv(f'{data_path}ml-100k.user', sep='\t',
                       names=['userId', 'age', 'gender', 'occupation', 'zipcode'])
    print(f"用户数据形状: {users.shape}")
    
    return ratings, movies, users


def load_ml1m_data(data_path='../data/ml-1m/'):
    """
    加载ML-1M数据集（DeepFM风格）
    
    Args:
        data_path: 数据路径
    
    Returns:
        ratings, movies, users: 各个数据表
    """
    print("正在加载ML-1M数据集...")
    
    # 加载评分数据
    ratings = pd.read_csv(f'{data_path}ratings.dat', sep='::', engine='python',
                         names=['userId', 'movieId', 'rating', 'timestamp'])
    print(f"评分数据形状: {ratings.shape}")
    
    # 加载电影数据
    movies = pd.read_csv(f'{data_path}movies.dat', sep='::', engine='python',
                        names=['movieId', 'title', 'genres'], encoding='latin-1')
    print(f"电影数据形状: {movies.shape}")
    
    # 加载用户数据
    users = pd.read_csv(f'{data_path}users.dat', sep='::', engine='python',
                       names=['userId', 'gender', 'age', 'occupation', 'zipcode'])
    # 删除occupation列（如DeepFM示例中所示）
    users = users.drop(columns=['occupation'])
    print(f"用户数据形状: {users.shape}")
    
    return ratings, movies, users


def create_deepfm_dataset(ratings, movies, users=None, sample_size=None, genre_separator='|'):
    """
    创建DeepFM数据集
    
    Args:
        ratings: 评分数据
        movies: 电影数据
        users: 用户数据（可选）
        sample_size: 采样大小（用于快速测试）
        genre_separator: 电影类型分隔符，默认为'|'，ML-100K使用空格' '
    
    Returns:
        data: 处理后的数据集
        field_dims: 字段维度字典
    """
    # 如果指定了采样大小，则进行采样
    if sample_size is not None:
        ratings = ratings.sample(n=min(sample_size, len(ratings)), random_state=42)
        print(f"采样后评分数据形状: {ratings.shape}")
    
    # 创建特征
    data = create_features(ratings, movies, users, genre_separator)
    
    # 计算字段维度
    field_dims = {col: data[col].nunique() for col in data.columns if col != 'rating'}
    
    print(f"数据集形状: {data.shape}")
    print(f"字段维度: {field_dims}")
    
    return data, field_dims


def plot_rating_distribution(ratings):
    """
    绘制评分分布图
    
    Args:
        ratings: 评分数据
    """
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    ratings['rating'].hist(bins=10, alpha=0.7)
    plt.title('评分分布')
    plt.xlabel('评分')
    plt.ylabel('频次')
    
    plt.subplot(1, 3, 2)
    ratings['rating'].value_counts().sort_index().plot(kind='bar')
    plt.title('各评分值频次')
    plt.xlabel('评分')
    plt.ylabel('频次')
    
    plt.subplot(1, 3, 3)
    ratings['rating'].value_counts().sort_index().plot(kind='pie', autopct='%1.1f%%')
    plt.title('评分比例')
    plt.ylabel('')
    
    plt.tight_layout()
    plt.show()


def plot_user_rating_distribution(ratings):
    """
    绘制用户评分分布图
    
    Args:
        ratings: 评分数据
    """
    user_rating_counts = ratings['userId'].value_counts()
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    user_rating_counts.hist(bins=50, alpha=0.7)
    plt.title('用户评分数分布')
    plt.xlabel('评分数量')
    plt.ylabel('用户数量')
    
    plt.subplot(1, 3, 2)
    user_rating_counts[user_rating_counts <= 1000].hist(bins=50, alpha=0.7)
    plt.title('用户评分数分布 (≤1000)')
    plt.xlabel('评分数量')
    plt.ylabel('用户数量')
    
    plt.subplot(1, 3, 3)
    user_rating_counts.plot(kind='box')
    plt.title('用户评分数箱线图')
    plt.ylabel('评分数量')
    
    plt.tight_layout()
    plt.show()


def save_processed_data(train_data, test_data, data_path='../data/'):
    """
    保存处理后的数据
    
    Args:
        train_data: 训练数据
        test_data: 测试数据
        data_path: 保存路径
    """
    train_data.to_csv(f'{data_path}processed_train_data.csv', index=False)
    test_data.to_csv(f'{data_path}processed_test_data.csv', index=False)
    
    print(f"训练集保存至: {data_path}processed_train_data.csv")
    print(f"测试集保存至: {data_path}processed_test_data.csv")


def load_processed_data(data_path='../data/'):
    """
    加载处理后的数据
    
    Args:
        data_path: 数据路径
    
    Returns:
        train_data, test_data: 训练集和测试集
    """
    try:
        train_data = pd.read_csv(f'{data_path}processed_train_data.csv')
        test_data = pd.read_csv(f'{data_path}processed_test_data.csv')
        print(f"训练集大小: {train_data.shape}")
        print(f"测试集大小: {test_data.shape}")
        return train_data, test_data
    except FileNotFoundError:
        print("请先运行数据预处理步骤")
        return None, None


# 评估指标类
class RecommendationEvaluator:
    """推荐系统评估器"""
    
    def __init__(self):
        pass
    
    def rmse(self, y_true, y_pred):
        """均方根误差"""
        from sklearn.metrics import mean_squared_error
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    def mae(self, y_true, y_pred):
        """平均绝对误差"""
        from sklearn.metrics import mean_absolute_error
        return mean_absolute_error(y_true, y_pred)
    
    def precision_at_k(self, y_true, y_pred, k=10):
        """Precision@K"""
        # 将评分转换为二分类（>3.5为喜欢）
        y_true_binary = (y_true > 3.5).astype(int)
        
        # 计算每个用户的Precision@K
        precisions = []
        for i in range(len(y_true_binary)):
            if np.sum(y_true_binary[i]) > 0:  # 只考虑有正样本的用户
                # 获取预测的前K个物品
                top_k_indices = np.argsort(y_pred[i])[-k:][::-1]
                # 计算前K个物品中有多少个是用户真正喜欢的
                precision = np.sum(y_true_binary[i][top_k_indices]) / k
                precisions.append(precision)
        
        return np.mean(precisions) if precisions else 0
    
    def recall_at_k(self, y_true, y_pred, k=10):
        """Recall@K"""
        # 将评分转换为二分类（>3.5为喜欢）
        y_true_binary = (y_true > 3.5).astype(int)
        
        # 计算每个用户的Recall@K
        recalls = []
        for i in range(len(y_true_binary)):
            if np.sum(y_true_binary[i]) > 0:  # 只考虑有正样本的用户
                # 获取预测的前K个物品
                top_k_indices = np.argsort(y_pred[i])[-k:][::-1]
                # 计算前K个物品中有多少个是用户真正喜欢的
                recall = np.sum(y_true_binary[i][top_k_indices]) / np.sum(y_true_binary[i])
                recalls.append(recall)
        
        return np.mean(recalls) if recalls else 0
    
    def ndcg_at_k(self, y_true, y_pred, k=10):
        """NDCG@K"""
        # 将评分转换为二分类（>3.5为喜欢）
        y_true_binary = (y_true > 3.5).astype(int)
        
        # 计算每个用户的NDCG@K
        ndcgs = []
        for i in range(len(y_true_binary)):
            if np.sum(y_true_binary[i]) > 0:  # 只考虑有正样本的用户
                # 获取预测的前K个物品
                top_k_indices = np.argsort(y_pred[i])[-k:][::-1]
                
                # 计算DCG@K
                dcg = 0
                for j, idx in enumerate(top_k_indices):
                    if y_true_binary[i][idx] == 1:
                        dcg += 1 / np.log2(j + 2)
                
                # 计算IDCG@K
                idcg = 0
                ideal_ranking = np.argsort(y_true_binary[i])[-k:][::-1]
                for j, idx in enumerate(ideal_ranking):
                    if y_true_binary[i][idx] == 1:
                        idcg += 1 / np.log2(j + 2)
                
                # 计算NDCG@K
                ndcg = dcg / idcg if idcg > 0 else 0
                ndcgs.append(ndcg)
        
        return np.mean(ndcgs) if ndcgs else 0
    
    def hit_rate_at_k(self, y_true, y_pred, k=10):
        """Hit Rate@K"""
        # 将评分转换为二分类（>3.5为喜欢）
        y_true_binary = (y_true > 3.5).astype(int)
        
        # 计算每个用户的Hit Rate@K
        hits = []
        for i in range(len(y_true_binary)):
            if np.sum(y_true_binary[i]) > 0:  # 只考虑有正样本的用户
                # 获取预测的前K个物品
                top_k_indices = np.argsort(y_pred[i])[-k:][::-1]
                # 检查前K个物品中是否有用户真正喜欢的
                hit = 1 if np.sum(y_true_binary[i][top_k_indices]) > 0 else 0
                hits.append(hit)
        
        return np.mean(hits) if hits else 0
    
    def evaluate(self, y_true, y_pred, k_values=[5, 10, 20]):
        """综合评估"""
        results = {}
        
        # 回归指标
        results['RMSE'] = self.rmse(y_true, y_pred)
        results['MAE'] = self.mae(y_true, y_pred)
        
        # 排序指标
        for k in k_values:
            results[f'Precision@{k}'] = self.precision_at_k(y_true, y_pred, k)
            results[f'Recall@{k}'] = self.recall_at_k(y_true, y_pred, k)
            results[f'NDCG@{k}'] = self.ndcg_at_k(y_true, y_pred, k)
            results[f'Hit Rate@{k}'] = self.hit_rate_at_k(y_true, y_pred, k)
        
        return results


print("推荐系统工具函数模块加载完成！")
