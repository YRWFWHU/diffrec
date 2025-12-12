"""
WhitenRec Embedding
先对语言embedding进行白化（SVD标准化），再使用Adapter投影
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Dict


class WhitenRecEmbedding(nn.Module):
    """
    WhitenRec: 白化语言embedding + Adapter
    
    1. 对语言embedding进行SVD分解
    2. 标准化（使方差为1）
    3. 使用Adapter投影到目标维度
    """
    
    def __init__(
        self,
        num_items: int,
        semantic_weight: np.ndarray,
        output_dim: int,
        scale: float = 40.0,
        freeze_semantic: bool = True,
        **kwargs
    ):
        """
        Args:
            num_items: 物品数量
            semantic_weight: 语义embedding矩阵 [n_items, semantic_dim]
            output_dim: 输出维度
            scale: 语义embedding缩放系数
            freeze_semantic: 是否冻结语义embedding
        """
        super().__init__()
        self.num_items = num_items
        self.scale = scale
        self.embedding_dim = output_dim
        
        # 白化处理
        whitened_emb = self._whiten_embeddings(semantic_weight * scale)
        self.semantic_dim = whitened_emb.shape[1]
        
        # 确保维度匹配
        if whitened_emb.shape[0] < num_items:
            padded = np.zeros((num_items, self.semantic_dim), dtype=np.float32)
            padded[:whitened_emb.shape[0]] = whitened_emb
            padded[whitened_emb.shape[0]:] = np.random.randn(
                num_items - whitened_emb.shape[0], self.semantic_dim
            ).astype(np.float32)
            whitened_emb = padded
        
        self.semantic_embedding = nn.Embedding.from_pretrained(
            torch.tensor(whitened_emb, dtype=torch.float32),
            freeze=freeze_semantic,
            padding_idx=0
        )
        
        # MLP Adapter
        self.adapter = nn.Sequential(
            nn.Linear(self.semantic_dim, output_dim),
            nn.GELU()
        )
    
    def _whiten_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """
        白化embedding
        
        1. 中心化
        2. SVD分解
        3. 标准化方差
        """
        # 中心化
        mean = np.mean(embeddings, axis=0)
        centered = embeddings - mean
        
        # 计算协方差矩阵并SVD分解
        cov = np.cov(centered, rowvar=False)
        U, S, _ = np.linalg.svd(cov, full_matrices=False)
        
        # 标准化投影矩阵
        # 将方差归一化为1
        diag = np.sqrt(1.0 / (S + 1e-8))
        projection = U @ np.diag(diag)
        
        # 投影
        whitened = centered @ projection
        
        return whitened.astype(np.float32)
    
    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """获取物品embedding"""
        semantic_emb = self.semantic_embedding(item_ids)
        return self.adapter(semantic_emb)
    
    def get_all_embeddings(self) -> torch.Tensor:
        """获取所有物品的embedding"""
        semantic_emb = self.semantic_embedding.weight
        return self.adapter(semantic_emb)
    
    def extra_loss(self) -> Dict[str, torch.Tensor]:
        return {}










