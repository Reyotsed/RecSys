# main.ipynb - 某个新的 Cell

from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np

class MovieDataLoader(Dataset):
    def __init__(self, dataframe):
        self.users = torch.tensor(dataframe['userId'].values, dtype=torch.long)
        self.items = torch.tensor(dataframe['movieId'].values, dtype=torch.long)
        # 将 genre_ids_padded 列表的列表转换成一个 tensor
        self.genres = torch.tensor(np.stack(dataframe['genre_ids_padded'].values), dtype=torch.long)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return {
            'userId': self.users[idx],
            'movieId': self.items[idx],
            'genres': self.genres[idx]
        }

