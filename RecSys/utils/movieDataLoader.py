import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import random

class MovieLensDataset(Dataset):
    def __init__(self, df, all_movie_ids, max_history_len):
        """
        初始化数据集
        
        Args:
            df (pd.DataFrame): 包含 'user_id', 'movie_id', 'label', 'history_sequence' 的 DataFrame。
                               这里我们假设 df 只包含正样本（label=1）。
            all_movie_ids (list or set): 数据集中所有电影ID的列表，用于负采样。
            max_history_len (int): 历史序列的最大长度。
        """
        self.df = df
        self.users = self.df['userId'].values
        self.items = self.df['movieId'].values
        self.labels = self.df['label'].values
        self.histories = self.df['history_sequence'].values
        
        # 将历史序列转换为用户->历史的字典，方便查找
        user_groups = df.groupby('userId')['movieId'].apply(set)
        self.user_history_map = user_groups.to_dict()
        
        self.all_movie_ids = list(all_movie_ids)
        self.max_history_len = max_history_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        获取一个样本，并进行动态负采样
        """
        user_id = self.users[idx]
        pos_item_id = self.items[idx]
        label = self.labels[idx]
        history_seq = self.histories[idx]
        
        # ---- 动态负采样 ----
        user_seen_items = self.user_history_map.get(user_id, set())
        neg_item_id = pos_item_id
        while neg_item_id in user_seen_items or neg_item_id == pos_item_id:
            neg_item_id = random.choice(self.all_movie_ids)
            
        # ---- 历史序列截断/填充 ----
        # 注意：这里的填充是在collate_fn中做的，这里只做截断
        history_seq = list(history_seq) # 确保是列表
        if len(history_seq) > self.max_history_len:
            # 保留最新的
            history_seq = history_seq[-self.max_history_len:]
        
        return {
            'user_id': user_id,
            'pos_item_id': pos_item_id,
            'neg_item_id': neg_item_id,
            'label': label,
            'history_seq': history_seq
        }
      
def collate_fn_for_recsys(batch):
    """
    自定义的 collate_fn 函数，用于处理推荐系统中的变长序列。
    
    Args:
        batch (list): 一个列表，每个元素是 Dataset.__getitem__ 返回的字典。
        
    Returns:
        dict: 包含批处理后张量的字典。
    """
    # 提取 batch 中每个样本的各个字段
    users = [d['user_id'] for d in batch]
    pos_items = [d['pos_item_id'] for d in batch]
    neg_items = [d['neg_item_id'] for d in batch]
    labels = [d['label'] for d in batch]
    hist_seqs = [d['history_seq'] for d in batch]

    # --- 对历史序列进行填充 ---
    # 1. 找到这个 batch 中最长的序列长度
    max_len_in_batch = max(len(s) for s in hist_seqs) if hist_seqs else 0
    
    # 2. 创建一个全零的矩阵用于存放填充后的序列
    # (batch_size, max_len_in_batch)
    padded_hist_seqs = np.zeros((len(batch), max_len_in_batch), dtype=np.int64)
    
    # 3. 创建一个掩码矩阵
    hist_masks = np.zeros((len(batch), max_len_in_batch), dtype=np.float32)

    # 4. 逐个填充
    for i, seq in enumerate(hist_seqs):
        seq_len = len(seq)
        padded_hist_seqs[i, :seq_len] = seq
        hist_masks[i, :seq_len] = 1.0

    # 将所有数据转换为 PyTorch 张量
    return {
        'user_id': torch.tensor(users, dtype=torch.long),
        'pos_item_id': torch.tensor(pos_items, dtype=torch.long),
        'neg_item_id': torch.tensor(neg_items, dtype=torch.long),
        'label': torch.tensor(labels, dtype=torch.long),
        'history_seq': torch.tensor(padded_hist_seqs, dtype=torch.long),
        'history_mask': torch.tensor(hist_masks, dtype=torch.float32)
    }