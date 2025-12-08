"""
评估器模块
实现Hit、NDCG、MRR等指标
"""
import torch
import numpy as np
from typing import Dict, List, Tuple


class Evaluator:
    """
    推荐系统评估器
    
    支持指标:
    - Hit@k: 命中率
    - NDCG@k: 归一化折损累积增益
    - MRR@k: 平均倒数排名
    """
    
    def __init__(self, config):
        self.config = config
        self.metrics = config.get("metrics", ["Hit", "NDCG", "MRR"])
        self.topk = config.get("topk", [5, 10, 20])
        
        # 确保是列表
        if not isinstance(self.metrics, list):
            self.metrics = [self.metrics]
        if not isinstance(self.topk, list):
            self.topk = [self.topk]
    
    def _get_rank(self, scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算目标物品的排名
        
        Args:
            scores: [B, N] 所有物品的分数
            target: [B] 目标物品ID
            
        Returns:
            [B] 目标物品的排名（从1开始）
        """
        # 获取目标物品的分数
        target_scores = scores.gather(1, target.view(-1, 1)).squeeze(1)  # [B]
        
        # 计算比目标分数高的物品数量
        rank = (scores > target_scores.unsqueeze(1)).sum(dim=1) + 1  # [B]
        
        return rank
    
    def hit_at_k(self, rank: torch.Tensor, k: int) -> float:
        """计算Hit@k"""
        return (rank <= k).float().mean().item()
    
    def ndcg_at_k(self, rank: torch.Tensor, k: int) -> float:
        """计算NDCG@k"""
        # 对于单个正样本，NDCG@k = 1/log2(rank+1) if rank <= k else 0
        dcg = torch.where(
            rank <= k,
            1.0 / torch.log2(rank.float() + 1),
            torch.zeros_like(rank.float())
        )
        return dcg.mean().item()
    
    def mrr_at_k(self, rank: torch.Tensor, k: int) -> float:
        """计算MRR@k"""
        # MRR@k = 1/rank if rank <= k else 0
        rr = torch.where(
            rank <= k,
            1.0 / rank.float(),
            torch.zeros_like(rank.float())
        )
        return rr.mean().item()
    
    def evaluate(self, scores: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            scores: [B, N] 所有物品的分数
            targets: [B] 目标物品ID
            
        Returns:
            评估结果字典
        """
        rank = self._get_rank(scores, targets)
        
        results = {}
        for metric in self.metrics:
            for k in self.topk:
                key = f"{metric}@{k}"
                if metric.lower() == "hit":
                    results[key] = self.hit_at_k(rank, k)
                elif metric.lower() == "ndcg":
                    results[key] = self.ndcg_at_k(rank, k)
                elif metric.lower() == "mrr":
                    results[key] = self.mrr_at_k(rank, k)
        
        return results
    
    def evaluate_batches(
        self, 
        model, 
        dataloader, 
        device: str
    ) -> Dict[str, float]:
        """
        在整个数据集上评估（逐batch计算rank以节省显存）
        
        Args:
            model: 推荐模型
            dataloader: 数据加载器
            device: 设备
            
        Returns:
            评估结果字典
        """
        model.eval()
        
        all_ranks = []
        
        with torch.no_grad():
            for batch in dataloader:
                # 移动到设备
                batch = {k: v.to(device) for k, v in batch.items()}
                
                # 获取预测分数
                scores = model.full_sort_predict(batch)  # [B, N]
                targets = batch["item_id"]  # [B]
                
                # 逐batch计算rank（节省显存）
                rank = self._get_rank(scores, targets)  # [B]
                all_ranks.append(rank)
                
                # 释放中间张量
                del scores
        
        # 合并所有rank（相比合并scores小很多）
        all_ranks = torch.cat(all_ranks, dim=0)  # [total_samples]
        
        # 计算指标
        results = self._compute_metrics(all_ranks)
        
        return results
    
    def _compute_metrics(self, rank: torch.Tensor) -> Dict[str, float]:
        """根据rank计算所有指标"""
        results = {}
        for metric in self.metrics:
            for k in self.topk:
                key = f"{metric}@{k}"
                if metric.lower() == "hit":
                    results[key] = self.hit_at_k(rank, k)
                elif metric.lower() == "ndcg":
                    results[key] = self.ndcg_at_k(rank, k)
                elif metric.lower() == "mrr":
                    results[key] = self.mrr_at_k(rank, k)
        return results
    
    def format_results(self, results: Dict[str, float]) -> str:
        """格式化评估结果"""
        lines = []
        for metric in self.metrics:
            values = []
            for k in self.topk:
                key = f"{metric}@{k}"
                if key in results:
                    values.append(f"{metric}@{k}: {results[key]:.4f}")
            lines.append("  ".join(values))
        return "\n".join(lines)

