import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import time

class BiasSVD(nn.Module):
    def __init__(self,num_users,num_items,embedding_size) -> None:
        super(BiasSVD,self).__init__()

        self.w0 = nn.Parameter(torch.randn(1))
        self.user_matrix = nn.Embedding(num_users,embedding_size)
        self.item_matrix = nn.Embedding(num_items,embedding_size)
        self.user_bias = nn.Embedding(num_users,1)
        self.item_bias = nn.Embedding(num_items,1)

        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.w0,0,0.01)
        nn.init.normal_(self.user_matrix.weight,0,0.01)
        nn.init.normal_(self.user_bias.weight,0,0.01)
        nn.init.normal_(self.item_matrix.weight,0,0.01)
        nn.init.normal_(self.item_bias.weight,0,0.01)

    def forward(self,userID,itemID):
        # 获取用户和物品的嵌入向量
        user_emb = self.user_matrix(userID)  # [batch_size, embedding_size]
        item_emb = self.item_matrix(itemID)  # [batch_size, embedding_size]
        
        # 计算点积：每个用户-物品对的评分
        prediction = torch.sum(user_emb * item_emb, dim=1, keepdim=True)  # [batch_size, 1]
        
        # 添加偏置项
        user_bias = self.user_bias(userID)  # [batch_size, 1]
        item_bias = self.item_bias(itemID)  # [batch_size, 1]
        prediction = prediction + user_bias + item_bias + self.w0
        
        return prediction.squeeze()  # [batch_size]

    def fit(self,train_data,test_data,device,epochs,batch_size,scheduler,criterion,optimizer,max_grad_norm,model_save_path):
        self.to(device)
        best_rmse = float('inf')
        for epoch in range(epochs):
            self.train()
            total_loss = 0
            num_batches = 0
            
            shuffled_train_data = train_data.sample(frac=1).reset_index(drop=True)
            for i in range(0,len(shuffled_train_data),batch_size):
                batch_data = shuffled_train_data.iloc[i:i+batch_size]
                if len(batch_data) < 2: continue
                
                user_ids = torch.tensor(batch_data['userId'].values, dtype=torch.long, device=device)
                item_ids = torch.tensor(batch_data['movieId'].values, dtype=torch.long, device=device)
                ratings = torch.tensor(batch_data['rating'].values, dtype=torch.float32, device=device)
                
                predictions = self(user_ids,item_ids)
                loss = criterion(predictions,ratings)
                
                optimizer.zero_grad()
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
            avg_loss = total_loss / num_batches
                
            scheduler.step(avg_loss)
            
            current_lr = optimizer.param_groups[0]['lr']
            
            if (epoch + 1) % 5 == 0:
                rmse = self.evaluate(test_data, device)
                if rmse < best_rmse:
                    best_rmse = rmse
                    torch.save(self.state_dict(), model_save_path)
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, RMSE: {rmse:.4f}, LR: {current_lr:.6f}")
            else:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")  

        if best_rmse != float('inf'):
            self.load_state_dict(torch.load(model_save_path))
        print(f"最佳RMSE: {best_rmse:.4f}")
        return self

    def evaluate(self, test_data, device):
        """评估模型性能"""
        self.eval()  # 设置为评估模式
        
        with torch.no_grad():
            # 获取测试数据的用户ID、物品ID和真实评分
            user_ids = torch.tensor(test_data['userId'].values, dtype=torch.long).to(device)
            item_ids = torch.tensor(test_data['movieId'].values, dtype=torch.long).to(device)
            true_ratings = torch.tensor(test_data['rating'].values, dtype=torch.float32).to(device)
            
            # 获取预测评分
            pred_ratings = self(user_ids, item_ids)  # [batch_size]
            
            # 计算MSE和RMSE
            mse = torch.mean((pred_ratings - true_ratings) ** 2)
            rmse = torch.sqrt(mse)
            
        return rmse.item()