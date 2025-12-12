"""
UniSRec Embedding
使用MoE (Mixture of Experts) Adapter投影语言embedding
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class PWLayer(nn.Module):
    """Single Parametric Whitening Layer"""
    
    def __init__(self, input_size: int, output_size: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.bias = nn.Parameter(torch.zeros(input_size), requires_grad=True)
        self.lin = nn.Linear(input_size, output_size, bias=False)
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.lin.weight, mean=0.0, std=0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(self.dropout(x) - self.bias)


class MoEAdaptorLayer(nn.Module):
    """MoE-enhanced Adaptor"""
    
    def __init__(
        self, 
        n_experts: int, 
        input_dim: int, 
        output_dim: int, 
        dropout: float = 0.0, 
        noise: bool = True
    ):
        super().__init__()
        self.n_experts = n_experts
        self.noisy_gating = noise
        
        self.experts = nn.ModuleList([
            PWLayer(input_dim, output_dim, dropout) 
            for _ in range(n_experts)
        ])
        self.w_gate = nn.Parameter(torch.zeros(input_dim, n_experts), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(input_dim, n_experts), requires_grad=True)
    
    def noisy_top_k_gating(
        self, 
        x: torch.Tensor, 
        train: bool, 
        noise_epsilon: float = 1e-2
    ) -> torch.Tensor:
        clean_logits = x @ self.w_gate
        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = F.softplus(raw_noise_stddev) + noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits
        else:
            logits = clean_logits
        
        gates = F.softmax(logits, dim=-1)
        return gates
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.noisy_top_k_gating(x, self.training)  # (..., n_experts)
        expert_outputs = [
            self.experts[i](x).unsqueeze(-2) 
            for i in range(self.n_experts)
        ]  # [(..., 1, output_dim)]
        expert_outputs = torch.cat(expert_outputs, dim=-2)  # (..., n_experts, output_dim)
        weighted_outputs = gates.unsqueeze(-1) * expert_outputs
        return weighted_outputs.sum(dim=-2)


class UniSRecEmbedding(nn.Module):
    """
    UniSRec: 使用MoE Adapter投影语言embedding
    
    多个expert + gating network
    """
    
    def __init__(
        self,
        num_items: int,
        semantic_weight: np.ndarray,
        output_dim: int,
        n_experts: int = 8,
        scale: float = 40.0,
        dropout: float = 0.2,
        freeze_semantic: bool = True,
        **kwargs
    ):
        """
        Args:
            num_items: 物品数量
            semantic_weight: 语义embedding矩阵 [n_items, semantic_dim]
            output_dim: 输出维度
            n_experts: expert数量
            scale: 语义embedding缩放系数
            dropout: dropout率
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
            padded[semantic_weight.shape[0]:] = np.random.randn(
                num_items - semantic_weight.shape[0], self.semantic_dim
            ).astype(np.float32)
            semantic_weight = padded
        
        self.semantic_embedding = nn.Embedding.from_pretrained(
            torch.tensor(semantic_weight, dtype=torch.float32),
            freeze=freeze_semantic,
            padding_idx=0
        )
        
        # MoE Adapter
        self.adapter = MoEAdaptorLayer(
            n_experts=n_experts,
            input_dim=self.semantic_dim,
            output_dim=output_dim,
            dropout=dropout,
            noise=True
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










