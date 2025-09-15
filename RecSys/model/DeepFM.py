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
        # 初始化偏置项
        nn.init.normal_(self.w0, 0, 0.01)
        
        # 初始化一阶项权重
        nn.init.normal_(self.w1_user.weight, 0, 0.01)
        nn.init.normal_(self.w1_item.weight, 0, 0.01)
        
        # 初始化嵌入层权重
        nn.init.normal_(self.user_embedding.weight, 0, 0.01)
        nn.init.normal_(self.item_embedding.weight, 0, 0.01)
        
        # 初始化DNN层权重
        for layer in self.dnn:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
    
    def forward(self, userID, itemID):
        # 获取embedding
        user_emb = self.user_embedding(userID)  # [batch_size, embedding_size]
        item_emb = self.item_embedding(itemID)  # [batch_size, embedding_size]
        
        # DNN部分
        x = torch.cat([user_emb, item_emb], dim=1)  # [batch_size, embedding_size * 2]
        prediction_dnn = self.dnn(x)  # [batch_size, 1]
        
        # FM部分
        # 一阶项
        first_order = self.w1_user(userID).squeeze() + self.w1_item(itemID).squeeze() + self.w0  # [batch_size]
        
        # 二阶项：计算用户和物品嵌入之间的交互
        # 使用FM的优化公式：0.5 * (sum^2 - sum_of_squares)
        interaction = user_emb * item_emb  # [batch_size, embedding_size]
        sum_square = torch.sum(interaction, dim=1) ** 2  # [batch_size]
        square_sum = torch.sum(interaction ** 2, dim=1)  # [batch_size]
        second_order = 0.5 * (sum_square - square_sum)  # [batch_size]
        
        # 组合FM和DNN
        prediction_fm = first_order + second_order  # [batch_size]
        prediction = prediction_fm + prediction_dnn.squeeze()  # [batch_size]
        
        return prediction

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

    def fit(self,train_data,test_data,device,epochs,batch_size,scheduler,criterion,optimizer,max_grad_norm,model_save_path):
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

            if (epoch + 1) % 5 == 0:
                rmse = self.evaluate(test_data, device)
                if rmse < best_rmse:
                    best_rmse = rmse
                    torch.save(self.state_dict(), model_save_path)
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, RMSE: {rmse:.4f}, LR: {current_lr:.6f}")
            else:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
        print("训练完成")

        if best_rmse != float('inf'):
            self.load_state_dict(torch.load(model_save_path))
        print(f"最佳RMSE: {best_rmse:.4f}")
        return self