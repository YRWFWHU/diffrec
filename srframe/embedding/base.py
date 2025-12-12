"""
基础Embedding类
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Dict, Any


class ItemEmbedding(nn.Module):
    """
    纯ID Embedding基类
    
    标准的可学习embedding lookup table
    """
    
    def __init__(
        self,
        num_items: int,
        embedding_dim: int,
        padding_idx: int = 0,
        init_type: str = "normal",
        pretrained_weight: Optional[np.ndarray] = None,
        freeze: bool = False,
        **kwargs
    ):
        """
        Args:
            num_items: 物品数量（包含padding）
            embedding_dim: embedding维度
            padding_idx: padding索引
            init_type: 初始化方式 (normal, uniform, zeros, xavier, orthogonal)
            pretrained_weight: 预训练权重
            freeze: 是否冻结权重
        """
        super().__init__()
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        
        # 创建embedding层
        self.embedding = nn.Embedding(
            num_embeddings=num_items,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )
        
        # 初始化
        if pretrained_weight is not None:
            self._init_from_pretrained(pretrained_weight, freeze)
        else:
            self._init_weights(init_type)
    
    def _init_weights(self, init_type: str):
        """初始化权重"""
        if init_type == "normal":
            nn.init.normal_(self.embedding.weight, mean=0, std=1)
        elif init_type == "uniform":
            nn.init.uniform_(self.embedding.weight, a=-1, b=1)
        elif init_type == "zeros":
            nn.init.zeros_(self.embedding.weight)
        elif init_type == "xavier":
            nn.init.xavier_uniform_(self.embedding.weight)
        elif init_type == "orthogonal":
            nn.init.orthogonal_(self.embedding.weight)
        else:
            raise ValueError(f"Unknown init_type: {init_type}")
        
        # padding位置置零
        if self.padding_idx is not None:
            self.embedding.weight.data[self.padding_idx].zero_()
    
    def _init_from_pretrained(self, weight: np.ndarray, freeze: bool):
        """从预训练权重初始化"""
        weight_tensor = torch.tensor(weight, dtype=torch.float32)
        
        # 处理维度不匹配
        if weight_tensor.shape[0] != self.num_items:
            # 创建完整的权重矩阵
            full_weight = torch.zeros(self.num_items, self.embedding_dim)
            min_items = min(weight_tensor.shape[0], self.num_items)
            full_weight[:min_items] = weight_tensor[:min_items, :self.embedding_dim]
            weight_tensor = full_weight
        
        self.embedding = nn.Embedding.from_pretrained(
            weight_tensor,
            freeze=freeze,
            padding_idx=self.padding_idx
        )
    
    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """
        获取物品embedding
        
        Args:
            item_ids: 物品ID tensor [..., ]
            
        Returns:
            embedding tensor [..., embedding_dim]
        """
        return self.embedding(item_ids)
    
    def get_all_embeddings(self) -> torch.Tensor:
        """获取所有物品的embedding"""
        return self.embedding.weight
    
    def extra_loss(self) -> Dict[str, torch.Tensor]:
        """额外的损失项（如正则化）"""
        return {}


class SemanticEmbedding(nn.Module):
    """
    语义Embedding
    
    直接使用预加载的语义embedding（如text embedding）
    """
    
    def __init__(
        self,
        num_items: int,
        semantic_weight: np.ndarray,
        output_dim: Optional[int] = None,
        scale: float = 1.0,
        freeze: bool = True,
        use_adapter: bool = False,
        **kwargs
    ):
        """
        Args:
            num_items: 物品数量
            semantic_weight: 语义embedding矩阵 [num_items, semantic_dim]
            output_dim: 输出维度（如果指定，会添加投影层）
            scale: 缩放系数
            freeze: 是否冻结语义embedding
            use_adapter: 是否使用adapter投影
        """
        super().__init__()
        self.num_items = num_items
        self.scale = scale
        
        # 处理语义embedding
        semantic_weight = semantic_weight * scale
        self.semantic_dim = semantic_weight.shape[1]
        
        # 确保维度匹配
        if semantic_weight.shape[0] < num_items:
            # padding
            padded = np.zeros((num_items, self.semantic_dim), dtype=np.float32)
            padded[:semantic_weight.shape[0]] = semantic_weight
            semantic_weight = padded
        
        self.semantic_embedding = nn.Embedding.from_pretrained(
            torch.tensor(semantic_weight, dtype=torch.float32),
            freeze=freeze,
            padding_idx=0
        )
        
        # 输出投影
        self.output_dim = output_dim or self.semantic_dim
        self.embedding_dim = self.output_dim
        
        if use_adapter and output_dim and output_dim != self.semantic_dim:
            self.adapter = nn.Sequential(
                nn.Linear(self.semantic_dim, output_dim),
                nn.GELU()
            )
        else:
            self.adapter = None
            self.embedding_dim = self.semantic_dim
    
    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        """获取物品embedding"""
        emb = self.semantic_embedding(item_ids)
        if self.adapter is not None:
            emb = self.adapter(emb)
        return emb
    
    def get_all_embeddings(self) -> torch.Tensor:
        """获取所有物品的embedding"""
        emb = self.semantic_embedding.weight
        if self.adapter is not None:
            emb = self.adapter(emb)
        return emb
    
    def extra_loss(self) -> Dict[str, torch.Tensor]:
        return {}










