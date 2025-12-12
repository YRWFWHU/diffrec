"""
RLMRec Embedding
ID embedding + 语义重建对比loss
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class RLMRecEmbedding(nn.Module):
    """
    RLMRec: ID embedding + 语义重建loss
    
    - ID embedding是可训练的
    - 通过reconstructor使ID embedding与语义embedding对齐
    - 支持两种对齐方式：
      - contrastive: 语义->ID，使语义embedding重建的ID接近真实ID
      - generative: ID->语义，使ID embedding重建的语义接近真实语义
    """
    
    def __init__(
        self,
        num_items: int,
        semantic_weight: np.ndarray,
        output_dim: int,
        scale: float = 40.0,
        alignment_type: str = "contrastive",  # "contrastive" or "generative"
        init_type: str = "normal",
        freeze_semantic: bool = True,
        **kwargs
    ):
        """
        Args:
            num_items: 物品数量
            semantic_weight: 语义embedding矩阵
            output_dim: 输出维度
            scale: 语义embedding缩放系数
            alignment_type: 对齐方式
            init_type: ID embedding初始化方式
            freeze_semantic: 是否冻结语义embedding
        """
        super().__init__()
        self.num_items = num_items
        self.scale = scale
        self.embedding_dim = output_dim
        self.alignment_type = alignment_type
        
        # 处理语义embedding
        semantic_weight = semantic_weight.astype(np.float32) * scale
        self.semantic_dim = semantic_weight.shape[1]
        
        # 确保维度匹配
        if semantic_weight.shape[0] < num_items:
            padded = np.zeros((num_items, self.semantic_dim), dtype=np.float32)
            padded[:semantic_weight.shape[0]] = semantic_weight
            padded[semantic_weight.shape[0]:] = np.random.randn(
                num_items - semantic_weight.shape[0], self.semantic_dim
            ).astype(np.float32)
            semantic_weight = padded
        
        # 语义embedding（冻结）
        self.semantic_embedding = nn.Embedding.from_pretrained(
            torch.tensor(semantic_weight, dtype=torch.float32),
            freeze=freeze_semantic,
            padding_idx=0
        )
        
        # ID embedding（可训练）
        self.id_embedding = nn.Embedding(
            num_embeddings=num_items,
            embedding_dim=output_dim,
            padding_idx=0
        )
        self._init_id_embedding(init_type)
        
        # Reconstructor
        hidden_dim = (self.semantic_dim + output_dim) // 2
        if alignment_type == "contrastive":
            # 语义 -> ID
            self.reconstructor = nn.Sequential(
                nn.Linear(self.semantic_dim, hidden_dim),
                nn.LeakyReLU(),
                nn.Linear(hidden_dim, output_dim)
            )
        else:  # generative
            # ID -> 语义
            self.reconstructor = nn.Sequential(
                nn.Linear(output_dim, hidden_dim),
                nn.LeakyReLU(),
                nn.Linear(hidden_dim, self.semantic_dim)
            )
    
    def _init_id_embedding(self, init_type: str):
        """初始化ID embedding"""
        if init_type == "normal":
            nn.init.normal_(self.id_embedding.weight, mean=0, std=1)
        elif init_type == "uniform":
            nn.init.uniform_(self.id_embedding.weight, a=-1, b=1)
        elif init_type == "zeros":
            nn.init.zeros_(self.id_embedding.weight)
        elif init_type == "xavier":
            nn.init.xavier_uniform_(self.id_embedding.weight)
        
        # padding位置置零
        self.id_embedding.weight.data[0].zero_()
    
    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """获取物品embedding (只返回ID embedding)"""
        return self.id_embedding(item_ids)
    
    def get_all_embeddings(self) -> torch.Tensor:
        """获取所有物品的embedding"""
        return self.id_embedding.weight
    
    def reconstruct_contrastive_loss(self) -> torch.Tensor:
        """
        对比重建loss
        使语义embedding重建的ID接近真实ID embedding
        """
        semantic_emb = self.semantic_embedding.weight[1:]  # 排除padding
        id_emb = self.id_embedding.weight[1:]
        
        # 重建
        rec_id_emb = self.reconstructor(semantic_emb)
        
        # 归一化
        rec_id_emb = F.normalize(rec_id_emb, p=2, dim=-1)
        id_emb = F.normalize(id_emb, p=2, dim=-1)
        
        # 余弦相似度loss
        loss = 1 - (rec_id_emb * id_emb).sum() / (self.num_items - 1)
        return loss
    
    def reconstruct_generative_loss(self) -> torch.Tensor:
        """
        生成重建loss
        使ID embedding重建的语义接近真实语义embedding
        """
        semantic_emb = self.semantic_embedding.weight[1:]  # 排除padding
        id_emb = self.id_embedding.weight[1:]
        
        # 重建
        rec_semantic_emb = self.reconstructor(id_emb)
        
        # 归一化
        rec_semantic_emb = F.normalize(rec_semantic_emb, p=2, dim=-1)
        semantic_emb = F.normalize(semantic_emb, p=2, dim=-1)
        
        # 余弦相似度loss
        loss = 1 - (rec_semantic_emb * semantic_emb).sum() / (self.num_items - 1)
        return loss
    
    def extra_loss(self) -> Dict[str, torch.Tensor]:
        """返回重建loss"""
        if self.alignment_type == "contrastive":
            return {"recon_loss": self.reconstruct_contrastive_loss()}
        else:
            return {"recon_loss": self.reconstruct_generative_loss()}










