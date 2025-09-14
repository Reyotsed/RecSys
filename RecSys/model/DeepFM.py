import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
import torch
import torch.nn as nn
import torch.optim as optim

class DeepFM(nn.Module):
    def __init__(self, num_users, num_items, embedding_size, hidden_dims):
        super(DeepFM, self).__init__()
        
        # Embedding层
        self.user_embedding = nn.Embedding(num_embeddings=num_users, embedding_dim=embedding_size)
        self.item_embedding = nn.Embedding(num_embeddings=num_items, embedding_dim=embedding_size)

        # FM层参数
        self.w0 = nn.Parameter(torch.randn(1))

        self.w1_user = nn.Embedding(num_users, 1)
        self.w1_item = nn.Embedding(num_items, 1)
        
        # DNN层
        input_dim = embedding_size * 2

        dnn_layers = []
        dnn_layers.append(nn.Linear(input_dim, hidden_dims[0]))
        dnn_layers.append(nn.ReLU())
        dnn_layers.append(nn.Dropout(0.3))
        
        for i in range(len(hidden_dims) - 1):
            dnn_layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1]))
            dnn_layers.append(nn.ReLU())
            dnn_layers.append(nn.Dropout(0.3))
        
        dnn_layers.append(nn.Linear(hidden_dims[-1], 1))
        self.dnn = nn.Sequential(*dnn_layers)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.w0, 0, 0.01)
        nn.init.normal_(self.w1_user.weight, 0, 0.01)
        nn.init.normal_(self.w1_item.weight, 0, 0.01)
        nn.init.normal_(self.user_embedding.weight, 0, 0.01)
        nn.init.normal_(self.item_embedding.weight, 0, 0.01)
    
    def forward(self, userID, itemID):
        # 获取embedding
        user_emb = self.user_embedding(userID)
        item_emb = self.item_embedding(itemID)
        
        # DNN部分
        x = torch.cat([user_emb, item_emb], dim=1)
        prediction_dnn = self.dnn(x)
        
        # FM部分
        first_order = self.w1_user(userID) + self.w1_item(itemID) + self.w0
        
        # 二阶项
        sum_square = torch.sum(x, dim=1) ** 2
        square_sum = torch.sum(x ** 2, dim=1)
        second_order = 0.5*(sum_square - square_sum)
        
        prediction_fm = first_order + second_order.unsqueeze(1)
        prediction = prediction_fm + prediction_dnn
        
        return prediction.squeeze(1)

    def evaluate(self,test_data,device):
        self.eval()
        with torch.no_grad():
            user_ids = torch.tensor(test_data['userId'].values, dtype=torch.long).to(device)
            item_ids = torch.tensor(test_data['movieId'].values, dtype=torch.long).to(device)
            ratings = torch.tensor(test_data['rating'].values, dtype=torch.float32).to(device)

            predictions = self.forward(user_ids,item_ids)
            mse = nn.MSELoss()(predictions,ratings)
            rmse = torch.sqrt(mse)
        return rmse.item()

    def fit(self,train_data,test_data,device,epochs,batch_size,scheduler,criterion,optimizer,max_grad_norm):
        for epoch in range(epochs):
            self.train()
            total_loss = 0
            num_batches = 0
            for i in range(0,len(train_data),batch_size):
                batch_data = train_data.iloc[i:i+batch_size]
                user_ids = torch.tensor(batch_data['userId'].values, dtype=torch.long).to(device)
                item_ids = torch.tensor(batch_data['movieId'].values, dtype=torch.long).to(device)
                ratings = torch.tensor(batch_data['rating'].values, dtype=torch.float32).to(device)

                predictions = self.forward(user_ids,item_ids)
                loss = criterion(predictions,ratings)

                optimizer.zero_grad()
                loss.backward()

                # 添加梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches

            # 更新学习率
            scheduler.step(avg_loss)

            # 获取当前学习率
            current_lr = optimizer.param_groups[0]['lr']

            if (epoch + 1) % 10 == 0:
                rmse = self.evaluate(test_data, device)
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, RMSE: {rmse:.4f}, LR: {current_lr:.6f}")
            else:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
        print("训练完成")
        return self