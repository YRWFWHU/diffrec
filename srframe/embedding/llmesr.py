"""
LLMESR Embedding
Dual view (ID + 语言) + 对比正则化
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


class ContrastiveLoss(nn.Module):
    """LLMESR的对比损失"""
    
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        计算X和Y之间的对比损失
        """
        logits = (X @ Y.T) / self.temperature
        X_similarity = Y @ Y.T
        Y_similarity = X @ X.T
        targets = F.softmax(
            (X_similarity + Y_similarity) / 2 * self.temperature, 
            dim=-1
        )
        X_loss = self._cross_entropy(logits, targets)
        Y_loss = self._cross_entropy(logits.T, targets.T)
        loss = (Y_loss + X_loss) / 2.0
        return loss.mean()
    
    def _cross_entropy(
        self, 
        preds: torch.Tensor, 
        targets: torch.Tensor
    ) -> torch.Tensor:
        log_softmax = nn.LogSoftmax(dim=-1)
        loss = (-targets * log_softmax(preds)).sum(1)
        return loss


class LLMESREmbedding(nn.Module):
    """
    LLMESR: Dual view (ID + 语言) + 对比正则化
    
    - 同时维护ID embedding和语言embedding
    - 使用Adapter投影语言embedding
    - 通过对比损失使两者对齐
    - 输出时拼接两种表示
    """
    
    def __init__(
        self,
        num_items: int,
        semantic_weight: np.ndarray,
        output_dim: int,
        scale: float = 40.0,
        init_type: str = "normal",
        freeze_semantic: bool = True,
        contrastive_temp: float = 1.0,
        **kwargs
    ):
        """
        Args:
            num_items: 物品数量
            semantic_weight: 语义embedding矩阵
            output_dim: 单个view的输出维度（总输出为2*output_dim）
            scale: 语义embedding缩放系数
            init_type: ID embedding初始化方式
            freeze_semantic: 是否冻结语义embedding
            contrastive_temp: 对比损失温度
        """
        super().__init__()
        self.num_items = num_items
        self.scale = scale
        self.single_dim = output_dim
        self.embedding_dim = output_dim * 2  # 拼接两个view
        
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
        
        # 语义embedding
        self.semantic_embedding = nn.Embedding.from_pretrained(
            torch.tensor(semantic_weight, dtype=torch.float32),
            freeze=freeze_semantic,
            padding_idx=0
        )
        
        # 使用语义embedding初始化ID embedding
        init_weight = self._init_from_semantic(semantic_weight, output_dim)
        self.id_embedding = nn.Embedding.from_pretrained(
            torch.tensor(init_weight, dtype=torch.float32),
            freeze=False,
            padding_idx=0
        )
        
        # 语义Adapter
        self.semantic_adapter = nn.Sequential(
            nn.Linear(self.semantic_dim, self.semantic_dim // 2),
            nn.Linear(self.semantic_dim // 2, output_dim)
        )
        
        # 对比损失
        self.contrastive_loss = ContrastiveLoss(temperature=contrastive_temp)
    
    def _init_from_semantic(
        self, 
        semantic_weight: np.ndarray, 
        target_dim: int
    ) -> np.ndarray:
        """使用语义embedding投影初始化ID embedding"""
        # 中心化
        mean = np.mean(semantic_weight, axis=0)
        centered = semantic_weight - mean
        
        # SVD分解并截断
        cov = np.cov(centered, rowvar=False)
        U, S, _ = np.linalg.svd(cov, full_matrices=False)
        
        # 标准化投影
        diag = np.sqrt(1.0 / (S[:target_dim] + 1e-8))
        projection = U[:, :target_dim] @ np.diag(diag)
        
        projected = centered @ projection
        return projected.astype(np.float32)
    
    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """
        获取物品embedding
        
        返回ID和语义embedding的拼接
        """
        id_emb = self.id_embedding(item_ids)
        semantic_emb = self.semantic_embedding(item_ids)
        semantic_emb = self.semantic_adapter(semantic_emb)
        
        # 拼接
        return torch.cat([id_emb, semantic_emb], dim=-1)
    
    def forward_separate(
        self, 
        item_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        分别获取ID和语义embedding
        
        用于交叉注意力等场景
        """
        id_emb = self.id_embedding(item_ids)
        semantic_emb = self.semantic_embedding(item_ids)
        semantic_emb = self.semantic_adapter(semantic_emb)
        return id_emb, semantic_emb
    
    def get_all_embeddings(self) -> torch.Tensor:
        """获取所有物品的embedding"""
        id_emb = self.id_embedding.weight
        semantic_emb = self.semantic_adapter(self.semantic_embedding.weight)
        return torch.cat([id_emb, semantic_emb], dim=-1)
    
    def reg_loss(self, item_ids: torch.Tensor) -> torch.Tensor:
        """
        计算对比正则化loss
        
        Args:
            item_ids: 物品ID（不包含padding）
        """
        # 过滤padding
        valid_mask = item_ids != 0
        valid_ids = item_ids[valid_mask]
        
        if valid_ids.numel() == 0:
            return torch.tensor(0.0, device=item_ids.device)
        
        id_emb = self.id_embedding(valid_ids)
        semantic_emb = self.semantic_adapter(self.semantic_embedding(valid_ids))
        
        return self.contrastive_loss(id_emb, semantic_emb)
    
    def extra_loss(self) -> Dict[str, torch.Tensor]:
        """
        返回对比loss（需要在训练时通过reg_loss方法计算）
        """
        return {}










