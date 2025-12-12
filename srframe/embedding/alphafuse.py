"""
AlphaFuse Embedding
在语言embedding的null space中学习ID embedding
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Dict


class AlphaFuseEmbedding(nn.Module):
    """
    AlphaFuse: 在null space中融合语义和ID embedding
    
    核心思想：
    1. 对语言embedding进行SVD分解
    2. 找到null space（小奇异值对应的方向）
    3. 语义信息保留在rank space中
    4. ID embedding在null space中学习
    5. 最终融合：在null space维度上相加
    
    优势：语义和ID信息正交，不会相互干扰
    """
    
    def __init__(
        self,
        num_items: int,
        semantic_weight: np.ndarray,
        output_dim: int,
        null_thres: Optional[float] = None,
        null_dim: Optional[int] = 64,
        scale: float = 40.0,
        standardization: bool = True,
        cover: bool = False,
        init_type: str = "zeros",
        freeze_semantic: bool = True,
        **kwargs
    ):
        """
        Args:
            num_items: 物品数量
            semantic_weight: 语义embedding矩阵 [n_items, semantic_dim]
            output_dim: 输出维度
            null_thres: null space阈值（与null_dim二选一）
            null_dim: null space维度（与null_thres二选一）
            scale: 语义embedding缩放系数
            standardization: 是否标准化
            cover: True=拼接模式，False=相加模式
            init_type: ID embedding初始化方式
            freeze_semantic: 是否冻结语义embedding
        """
        super().__init__()
        self.num_items = num_items
        self.scale = scale
        self.cover = cover
        
        # SVD分解并投影语义embedding
        projected_emb, self.nullity = self._semantic_space_decomposition(
            semantic_weight * scale,
            output_dim,
            null_thres,
            null_dim,
            standardization
        )
        
        # 确定最终embedding维度
        if cover:
            self.embedding_dim = output_dim + self.nullity
        else:
            self.embedding_dim = output_dim
        
        # 确保维度匹配
        if projected_emb.shape[0] < num_items:
            padded = np.zeros((num_items, projected_emb.shape[1]), dtype=np.float32)
            padded[:projected_emb.shape[0]] = projected_emb
            padded[projected_emb.shape[0]:] = np.random.randn(
                num_items - projected_emb.shape[0], projected_emb.shape[1]
            ).astype(np.float32)
            projected_emb = padded
        
        # 语义embedding（投影后）
        self.semantic_embedding = nn.Embedding.from_pretrained(
            torch.tensor(projected_emb, dtype=torch.float32),
            freeze=freeze_semantic,
            padding_idx=0
        )
        
        # ID embedding（在null space中）
        self.id_embedding = nn.Embedding(
            num_embeddings=num_items,
            embedding_dim=self.nullity,
            padding_idx=0
        )
        self._init_id_embedding(init_type)
        
        print(f"AlphaFuse: semantic_dim={projected_emb.shape[1]}, "
              f"nullity={self.nullity}, output_dim={self.embedding_dim}, "
              f"cover={cover}")
    
    def _semantic_space_decomposition(
        self,
        embeddings: np.ndarray,
        target_dim: int,
        null_thres: Optional[float],
        null_dim: Optional[int],
        standardization: bool
    ) -> tuple:
        """
        语义空间分解
        
        1. 中心化
        2. SVD分解
        3. 确定null space
        4. 投影
        
        Returns:
            projected_emb: 投影后的embedding
            nullity: null space维度
        """
        # 中心化
        mean = np.mean(embeddings, axis=0)
        centered = embeddings - mean
        
        # 协方差矩阵的SVD分解
        cov = np.cov(centered, rowvar=False)
        U, S, _ = np.linalg.svd(cov, full_matrices=False)
        
        # 确定null space
        if null_thres is not None:
            # 基于阈值
            null_indices = np.where(S <= null_thres)[0]
            nullity = len(null_indices)
        elif null_dim is not None:
            nullity = null_dim
        else:
            nullity = 64  # 默认值
        
        # 构建投影矩阵
        projection_matrix = U[:, :target_dim]
        
        if standardization:
            # 标准化：使方差为1
            diag = np.sqrt(1.0 / (S[:target_dim] + 1e-8))
            projection_matrix = projection_matrix @ np.diag(diag)
        
        # 投影
        projected = centered @ projection_matrix
        
        return projected.astype(np.float32), nullity
    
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
        elif init_type == "orthogonal":
            nn.init.orthogonal_(self.id_embedding.weight)
        
        # padding位置置零
        self.id_embedding.weight.data[0].zero_()
    
    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """
        获取融合后的embedding
        
        cover=True: 拼接语义和ID embedding
        cover=False: 在null space维度上相加
        """
        semantic_emb = self.semantic_embedding(item_ids)
        id_emb = self.id_embedding(item_ids)
        
        if self.cover:
            # 拼接模式
            return torch.cat([semantic_emb, id_emb], dim=-1)
        else:
            # 相加模式：在最后nullity维度上加上ID embedding
            fused = semantic_emb.clone()
            fused[..., -self.nullity:] = semantic_emb[..., -self.nullity:] + id_emb
            return fused
    
    def get_all_embeddings(self) -> torch.Tensor:
        """获取所有物品的embedding"""
        semantic_emb = self.semantic_embedding.weight
        id_emb = self.id_embedding.weight
        
        if self.cover:
            return torch.cat([semantic_emb, id_emb], dim=-1)
        else:
            fused = semantic_emb.clone()
            fused[..., -self.nullity:] = semantic_emb[..., -self.nullity:] + id_emb
            return fused
    
    def extra_loss(self) -> Dict[str, torch.Tensor]:
        return {}










