import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
import torch
import torch.nn as nn
import torch.optim as optim

class DeepFM_Fixed(nn.Module):
    def __init__(self, num_users, num_items, embedding_size, hidden_dims, dropout_rate=0.3):
        super(DeepFM_Fixed, self).__init__()
        
        # Embedding层
        self.user_embedding = nn.Embedding(num_embeddings=num_users, embedding_dim=embedding_size)
        self.item_embedding = nn.Embedding(num_embeddings=num_items, embedding_dim=embedding_size)

        # FM层参数
        self.w0 = nn.Parameter(torch.randn(1))
        self.w1_user = nn.Embedding(num_users, 1)
        self.w1_item = nn.Embedding(num_items, 1)
        
        # DNN层 - 添加更多层和更好的结构
        input_dim = embedding_size * 2
        dnn_layers = []
        
        # 第一层
        dnn_layers.append(nn.Linear(input_dim, hidden_dims[0]))
        dnn_layers.append(nn.BatchNorm1d(hidden_dims[0]))  # 添加BatchNorm
        dnn_layers.append(nn.ReLU())
        dnn_layers.append(nn.Dropout(dropout_rate))
        
        # 中间层
        for i in range(len(hidden_dims) - 1):
            dnn_layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1]))
            dnn_layers.append(nn.BatchNorm1d(hidden_dims[i+1]))
            dnn_layers.append(nn.ReLU())
            dnn_layers.append(nn.Dropout(dropout_rate))
        
        # 输出层
        dnn_layers.append(nn.Linear(hidden_dims[-1], 1))
        self.dnn = nn.Sequential(*dnn_layers)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """改进的权重初始化"""
        # 初始化偏置项
        nn.init.constant_(self.w0, 0.0)
        
        # 初始化一阶项权重 - 使用更小的标准差
        nn.init.normal_(self.w1_user.weight, 0, 0.001)
        nn.init.normal_(self.w1_item.weight, 0, 0.001)
        
        # 初始化嵌入层权重 - 使用Xavier初始化
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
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
        interaction = user_emb * item_emb  # [batch_size, embedding_size]
        sum_square = torch.sum(interaction, dim=1) ** 2  # [batch_size]
        square_sum = torch.sum(interaction ** 2, dim=1)  # [batch_size]
        second_order = 0.5 * (sum_square - square_sum)  # [batch_size]
        
        # 组合FM和DNN
        prediction_fm = first_order + second_order  # [batch_size]
        prediction = prediction_fm + prediction_dnn.squeeze()  # [batch_size]
        
        return prediction

    def evaluate(self, test_data, device):
        """评估模型性能"""
        self.eval()
        with torch.no_grad():
            user_ids = torch.tensor(test_data['userId'].values, dtype=torch.long).to(device)
            item_ids = torch.tensor(test_data['movieId'].values, dtype=torch.long).to(device)
            ratings = torch.tensor(test_data['rating'].values, dtype=torch.float32).to(device)

            predictions = self.forward(user_ids, item_ids)
            mse = nn.MSELoss()(predictions, ratings)
            rmse = torch.sqrt(mse)
        return rmse.item()

    def fit(self, train_data, test_data, device, epochs, batch_size, scheduler, criterion, optimizer, max_grad_norm, model_save_path):
        """改进的训练方法"""
        best_rmse = float('inf')
        train_losses = []
        test_rmses = []
        
        # 添加早停机制
        patience = 10
        patience_counter = 0
        
        for epoch in range(epochs):
            self.train()
            total_loss = 0
            num_batches = 0

            # 打乱训练数据
            shuffled_train_data = train_data.sample(frac=1).reset_index(drop=True)
            
            for i in range(0, len(shuffled_train_data), batch_size):
                batch_data = shuffled_train_data.iloc[i:i+batch_size]
                if len(batch_data) < 2: 
                    continue

                user_ids = torch.tensor(batch_data['userId'].values, dtype=torch.long, device=device)
                item_ids = torch.tensor(batch_data['movieId'].values, dtype=torch.long, device=device)
                ratings = torch.tensor(batch_data['rating'].values, dtype=torch.float32, device=device)

                predictions = self.forward(user_ids, item_ids)
                loss = criterion(predictions, ratings)

                optimizer.zero_grad()
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches
            train_losses.append(avg_loss)

            # 更新学习率
            scheduler.step(avg_loss)

            # 获取当前学习率
            current_lr = optimizer.param_groups[0]['lr']

            # 每5个epoch评估一次
            if (epoch + 1) % 5 == 0:
                rmse = self.evaluate(test_data, device)
                test_rmses.append(rmse)
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    patience_counter = 0
                    torch.save(self.state_dict(), model_save_path)
                else:
                    patience_counter += 1
                
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, RMSE: {rmse:.4f}, LR: {current_lr:.6f}")
                
                # 早停检查
                if patience_counter >= patience:
                    print(f"早停触发！在epoch {epoch+1}停止训练")
                    break
            else:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
        
        print("训练完成")
        
        if best_rmse != float('inf'):
            self.load_state_dict(torch.load(model_save_path))
        print(f"最佳RMSE: {best_rmse:.4f}")
        
        return self, train_losses, test_rmses


class xDeepFM_Fixed(nn.Module):
    """修复的xDeepFM模型"""
    def __init__(self, num_users, num_items, embedding_size, hidden_dims, cin_layer_sizes, dropout_rate=0.3):
        super(xDeepFM_Fixed, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_size = embedding_size
        
        # Embedding层
        self.user_embedding = nn.Embedding(num_embeddings=num_users, embedding_dim=embedding_size)
        self.item_embedding = nn.Embedding(num_embeddings=num_items, embedding_dim=embedding_size)
        
        # FM层参数
        self.w0 = nn.Parameter(torch.randn(1))
        self.w1_user = nn.Embedding(num_users, 1)
        self.w1_item = nn.Embedding(num_items, 1)
        
        # 简化的CIN模块
        self.num_fields = 2
        from CIN import CompressedInteractionNet
        self.cin = CompressedInteractionNet(
            num_fields=self.num_fields,
            embedding_dim=embedding_size,
            cin_layer_sizes=cin_layer_sizes
        )
        
        # DNN部分 - 添加BatchNorm
        input_dim = embedding_size * 2
        dnn_layers = []
        dnn_layers.append(nn.Linear(input_dim, hidden_dims[0]))
        dnn_layers.append(nn.BatchNorm1d(hidden_dims[0]))
        dnn_layers.append(nn.ReLU())
        dnn_layers.append(nn.Dropout(dropout_rate))
        
        for i in range(len(hidden_dims) - 1):
            dnn_layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1]))
            dnn_layers.append(nn.BatchNorm1d(hidden_dims[i+1]))
            dnn_layers.append(nn.ReLU())
            dnn_layers.append(nn.Dropout(dropout_rate))
        
        dnn_layers.append(nn.Linear(hidden_dims[-1], 1))
        self.dnn = nn.Sequential(*dnn_layers)
        
        # CIN输出层
        cin_output_dim = sum(cin_layer_sizes)
        self.cin_linear = nn.Linear(cin_output_dim, 1)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """改进的权重初始化"""
        # 初始化偏置项
        nn.init.constant_(self.w0, 0.0)
        
        # 初始化一阶项权重
        nn.init.normal_(self.w1_user.weight, 0, 0.001)
        nn.init.normal_(self.w1_item.weight, 0, 0.001)
        
        # 初始化嵌入层权重
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        # 初始化DNN层权重
        for layer in self.dnn:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
        
        # 初始化CIN输出层权重
        nn.init.xavier_uniform_(self.cin_linear.weight)
        if self.cin_linear.bias is not None:
            nn.init.constant_(self.cin_linear.bias, 0)
    
    def forward(self, userID, itemID):
        """前向传播"""
        batch_size = userID.shape[0]
        
        # 获取embedding
        user_emb = self.user_embedding(userID)  # [batch_size, embedding_size]
        item_emb = self.item_embedding(itemID)  # [batch_size, embedding_size]
        
        # 1. FM部分 - 一阶项
        first_order = self.w1_user(userID).squeeze() + self.w1_item(itemID).squeeze() + self.w0
        
        # 2. FM部分 - 二阶项
        interaction = user_emb * item_emb  # [batch_size, embedding_size]
        sum_square = torch.sum(interaction, dim=1) ** 2  # [batch_size]
        square_sum = torch.sum(interaction ** 2, dim=1)  # [batch_size]
        second_order = 0.5 * (sum_square - square_sum)  # [batch_size]
        
        # 3. CIN部分
        cin_input = torch.stack([user_emb, item_emb], dim=1)  # [batch_size, 2, embedding_size]
        cin_output = self.cin(cin_input)
        cin_prediction = self.cin_linear(cin_output).squeeze()  # [batch_size]
        
        # 4. DNN部分
        dnn_input = torch.cat([user_emb, item_emb], dim=1)  # [batch_size, embedding_size * 2]
        dnn_prediction = self.dnn(dnn_input).squeeze()  # [batch_size]
        
        # 5. 组合所有部分
        prediction = first_order + second_order + cin_prediction + dnn_prediction
        
        return prediction
    
    def evaluate(self, test_data, device):
        """评估模型性能"""
        self.eval()
        with torch.no_grad():
            user_ids = torch.tensor(test_data['userId'].values, dtype=torch.long).to(device)
            item_ids = torch.tensor(test_data['movieId'].values, dtype=torch.long).to(device)
            ratings = torch.tensor(test_data['rating'].values, dtype=torch.float32).to(device)

            predictions = self.forward(user_ids, item_ids)
            mse = nn.MSELoss()(predictions, ratings)
            rmse = torch.sqrt(mse)
        return rmse.item()
    
    def fit(self, train_data, test_data, device, epochs, batch_size, scheduler, criterion, optimizer, max_grad_norm, model_save_path):
        """改进的训练方法"""
        best_rmse = float('inf')
        train_losses = []
        test_rmses = []
        
        # 添加早停机制
        patience = 10
        patience_counter = 0
        
        for epoch in range(epochs):
            self.train()
            total_loss = 0
            num_batches = 0

            # 打乱训练数据
            shuffled_train_data = train_data.sample(frac=1).reset_index(drop=True)
            
            for i in range(0, len(shuffled_train_data), batch_size):
                batch_data = shuffled_train_data.iloc[i:i+batch_size]
                if len(batch_data) < 2: 
                    continue

                user_ids = torch.tensor(batch_data['userId'].values, dtype=torch.long, device=device)
                item_ids = torch.tensor(batch_data['movieId'].values, dtype=torch.long, device=device)
                ratings = torch.tensor(batch_data['rating'].values, dtype=torch.float32, device=device)

                predictions = self.forward(user_ids, item_ids)
                loss = criterion(predictions, ratings)

                optimizer.zero_grad()
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches
            train_losses.append(avg_loss)

            # 更新学习率
            scheduler.step(avg_loss)

            # 获取当前学习率
            current_lr = optimizer.param_groups[0]['lr']

            # 每5个epoch评估一次
            if (epoch + 1) % 5 == 0:
                rmse = self.evaluate(test_data, device)
                test_rmses.append(rmse)
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    patience_counter = 0
                    torch.save(self.state_dict(), model_save_path)
                else:
                    patience_counter += 1
                
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, RMSE: {rmse:.4f}, LR: {current_lr:.6f}")
                
                # 早停检查
                if patience_counter >= patience:
                    print(f"早停触发！在epoch {epoch+1}停止训练")
                    break
            else:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
        
        print("训练完成")
        
        if best_rmse != float('inf'):
            self.load_state_dict(torch.load(model_save_path))
        print(f"最佳RMSE: {best_rmse:.4f}")
        
        return self, train_losses, test_rmses
