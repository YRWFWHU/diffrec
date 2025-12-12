"""
LLMInit Embedding
使用语言embedding初始化ID embedding（可训练）
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Dict


class LLMInitEmbedding(nn.Module):
    """
    LLMInit: 使用语言embedding初始化ID embedding
    
    可以选择直接使用语义embedding，或投影到目标维度后使用
    embedding是可训练的（freeze=False）
    """
    
    def __init__(
        self,
        num_items: int,
        semantic_weight: np.ndarray,
        output_dim: int,
        scale: float = 40.0,
        standardization: bool = True,
        **kwargs
    ):
        """
        Args:
            num_items: 物品数量
            semantic_weight: 语义embedding矩阵 [n_items, semantic_dim]
            output_dim: 输出维度
            scale: 语义embedding缩放系数
            standardization: 是否标准化
        """
        super().__init__()
        self.num_items = num_items
        self.scale = scale
        self.embedding_dim = output_dim
        
        # 处理语义embedding
        semantic_weight = semantic_weight.astype(np.float32) * scale
        semantic_dim = semantic_weight.shape[1]
        
        # 如果需要投影到不同维度，使用SVD截断
        if output_dim != semantic_dim:
            init_weight = self._project_embeddings(
                semantic_weight, 
                output_dim, 
                standardization
            )
        else:
            init_weight = semantic_weight
            if standardization:
                init_weight = self._standardize(init_weight)
        
        # 确保维度匹配
        if init_weight.shape[0] < num_items:
            padded = np.zeros((num_items, output_dim), dtype=np.float32)
            padded[:init_weight.shape[0]] = init_weight
            padded[init_weight.shape[0]:] = np.random.randn(
                num_items - init_weight.shape[0], output_dim
            ).astype(np.float32)
            init_weight = padded
        
        # 可训练的embedding
        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(init_weight, dtype=torch.float32),
            freeze=False,  # 可训练
            padding_idx=0
        )
    
    def _standardize(self, embeddings: np.ndarray) -> np.ndarray:
        """标准化embedding（零均值，单位方差）"""
        mean = np.mean(embeddings, axis=0, keepdims=True)
        std = np.std(embeddings, axis=0, keepdims=True) + 1e-8
        return ((embeddings - mean) / std).astype(np.float32)
    
    def _project_embeddings(
        self, 
        embeddings: np.ndarray, 
        target_dim: int,
        standardization: bool
    ) -> np.ndarray:
        """
        使用SVD将embedding投影到目标维度
        """
        # 中心化
        mean = np.mean(embeddings, axis=0)
        centered = embeddings - mean
        
        # SVD分解
        cov = np.cov(centered, rowvar=False)
        U, S, _ = np.linalg.svd(cov, full_matrices=False)
        
        # 截断到目标维度
        U_truncated = U[:, :target_dim]
        
        if standardization:
            # 标准化
            diag = np.sqrt(1.0 / (S[:target_dim] + 1e-8))
            projection = U_truncated @ np.diag(diag)
        else:
            projection = U_truncated
        
        # 投影
        projected = centered @ projection
        
        return projected.astype(np.float32)
    
    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """获取物品embedding"""
        return self.embedding(item_ids)
    
    def get_all_embeddings(self) -> torch.Tensor:
        """获取所有物品的embedding"""
        return self.embedding.weight
    
    def extra_loss(self) -> Dict[str, torch.Tensor]:
        return {}










