from pandas.core.generic import config
import torch
from torch.nn import functional as F
from torch import nn, Tensor
from math import sqrt
from recbole.data.dataset.sequential_dataset import SequentialDataset
from recbole.config.configurator import Config


class MSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.MSELoss()
    
    def forward(self, pred_emb, target_emb):
        return self.loss(pred_emb, target_emb)

class ContraLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, pred_emb):
        # 基于你提供的 codiffu.py 实现
        similarities = (F.cosine_similarity(pred_emb.unsqueeze(1), pred_emb.unsqueeze(0), dim=2) / self.temperature)
        positives = torch.diag(similarities)
        mask = ~torch.eye(len(pred_emb)).bool().to(pred_emb.device)
        negatives = similarities[mask].view(len(pred_emb), -1)
        logits = torch.cat([positives.unsqueeze(1), negatives], dim=1)
        labels = torch.zeros(len(pred_emb), dtype=torch.long, device=pred_emb.device)
        return F.cross_entropy(logits, labels)

class CELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.CrossEntropyLoss()
    
    def forward(self, pred_emb: Tensor, target_items: Tensor, item_embeddings: Tensor):
        # pred_emb @ item_embeddings.T -> [B, num_items]
        scores = torch.matmul(pred_emb, item_embeddings.T)
        return self.loss(scores, target_items)

class RepaLoss(nn.Module):
    def __init__(self, config: Config):
        super().__init__()

        embedding_size = config["embedding_size"]
        text_emb_size = config["text_emb_size"]
        projector_size = config["projector_size"] if "projector_size" in config else embedding_size * 2

        self.semantic_proj = nn.Sequential(
            nn.Linear(embedding_size, projector_size),
            nn.SiLU(),
            nn.Linear(projector_size, projector_size),
            nn.SiLU(),
            nn.Linear(projector_size, text_emb_size)
        )

        self.loss = nn.MSELoss()

    def forward(self, latents, align_target):
        return self.loss(self.semantic_proj(latents), align_target)

class DreamRecLoss(nn.Module):
    def __init__(self, config: config):
        super().__init__()
        self.loss = config["loss"]  # ['mse', 'contra', 'ce']
        self.loss_weights = config["loss_weight"]  # [1.0, 0.6, 1.0]

        
        # 动态创建 loss 模块
        self.losses = nn.ModuleDict()
        for loss_type in self.loss:
            if loss_type == "mse":
                self.losses["mse"] = MSELoss()
            elif loss_type == "contra":
                self.losses["contra"] = ContraLoss(config["temperature"])
            elif loss_type == "ce":
                self.losses["ce"] = CELoss()
            elif loss_type == "repa":
                self.losses["repa"] = RepaLoss(config)
    
    def forward(self, pred_emb=None, latents=None,target_emb=None, target_items=None, item_embeddings=None, align_target=None):
        """
        Args:
            pred_emb: 预测的 embedding [B, D]
            target_emb: 目标 embedding [B, D]
            target_items: 目标物品 ID [B] (用于 CE loss)
            item_embeddings: 所有物品的 embedding weight [num_items, D] (用于 CE loss)
            align_target: 语义 embedding [B, D_text] (用于 REPA loss)
        """
        total_loss = 0.0
        
        for loss_type, weight in zip(self.loss, self.loss_weights):
            if loss_type == "mse":
                total_loss += weight * self.losses["mse"](pred_emb, target_emb)
            
            elif loss_type == "contra":
                total_loss += weight * self.losses["contra"](pred_emb)
            
            elif loss_type == "ce":
                if target_items is None or item_embeddings is None:
                    raise ValueError("CE loss requires target_items and item_embeddings")
                total_loss += weight * self.losses["ce"](pred_emb, target_items, item_embeddings)
            
            elif loss_type == "repa":
                if align_target is None:
                    raise ValueError("REPA loss requires align_target")
                total_loss += weight * self.losses["repa"](latents, align_target)
        
        return total_loss