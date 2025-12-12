"""
MoRec Embedding
使用MLP Adapter将语言embedding投影到目标维度
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Dict


class MoRecEmbedding(nn.Module):
    """
    MoRec: 使用MLP Adapter投影语言embedding
    
    adapter = Linear(lang_dim, hidden_dim) + GELU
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
        
        # 处理语义embedding
        semantic_weight = semantic_weight.astype(np.float32) * scale
        self.semantic_dim = semantic_weight.shape[1]
        
        # 确保维度匹配
        if semantic_weight.shape[0] < num_items:
            padded = np.zeros((num_items, self.semantic_dim), dtype=np.float32)
            padded[:semantic_weight.shape[0]] = semantic_weight
            # 使用随机向量填充padding位置
            padded[semantic_weight.shape[0]:] = np.random.randn(
                num_items - semantic_weight.shape[0], self.semantic_dim
            ).astype(np.float32)
            semantic_weight = padded
        
        self.semantic_embedding = nn.Embedding.from_pretrained(
            torch.tensor(semantic_weight, dtype=torch.float32),
            freeze=freeze_semantic,
            padding_idx=0
        )
        
        # MLP Adapter
        self.adapter = nn.Sequential(
            nn.Linear(self.semantic_dim, output_dim),
            nn.GELU()
        )
    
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










