import torch
import numpy as np
import faiss

class VectorRetriever:
    """向量检索组件"""
    
    def __init__(self, dimension, index_type='flat'):
        """
        初始化向量检索器
        
        Args:
            dimension: 向量维度
            index_type: 索引类型 ('flat', 'ivf', 'hnsw')
        """
        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.is_built = False
        
    def build_index(self, embeddings, batch_size=1000):
        """
        构建向量索引
        
        Args:
            embeddings: 向量嵌入 (numpy array 或 torch tensor)
            batch_size: 批量处理大小
        """
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()
        
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        
        # 根据类型创建索引
        if self.index_type == 'flat':
            self.index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == 'ivf':
            # IVF索引，适合大规模数据
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
            self.index.train(embeddings)
        elif self.index_type == 'hnsw':
            # HNSW索引，适合高维数据
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
        
        # 添加向量到索引
        self.index.add(embeddings)
        self.is_built = True
        
        # print(f"向量索引构建完成，包含 {len(embeddings)} 个向量")
    
    def search(self, query_embeddings, k=10):
        """
        搜索最相似的向量
        
        Args:
            query_embeddings: 查询向量 (numpy array 或 torch tensor)
            k: 返回的top-k数量
            
        Returns:
            (scores, indices): 相似度分数和索引
        """
        if not self.is_built:
            raise ValueError("请先调用 build_index() 构建索引")
        
        if isinstance(query_embeddings, torch.Tensor):
            query_embeddings = query_embeddings.cpu().numpy()
        
        if query_embeddings.dtype != np.float32:
            query_embeddings = query_embeddings.astype(np.float32)
        
        if query_embeddings.ndim == 1:
            query_embeddings = query_embeddings.reshape(1, -1)
        
        scores, indices = self.index.search(query_embeddings, k)
        return scores, indices
    
    def add_vectors(self, embeddings):
        """添加新向量到现有索引"""
        if not self.is_built:
            raise ValueError("请先构建索引")
        
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()
        
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        
        self.index.add(embeddings)
        print(f"添加了 {len(embeddings)} 个新向量")
    
    def remove_vectors(self, indices):
        """从索引中移除向量"""
        if not self.is_built:
            raise ValueError("请先构建索引")
        
        if hasattr(self.index, 'remove_ids'):
            self.index.remove_ids(np.array(indices))
            print(f"移除了 {len(indices)} 个向量")
        else:
            print("当前索引类型不支持移除操作")
    
    def get_stats(self):
        """获取索引统计信息"""
        if not self.is_built:
            return {"status": "未构建"}
        
        stats = {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "index_type": self.index_type
        }
        
        if hasattr(self.index, 'is_trained'):
            stats["is_trained"] = self.index.is_trained
        
        return stats
