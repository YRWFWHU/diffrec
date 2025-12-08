"""
数据加载器模块（采用RecBole统一索引设计）

预处理数据结构:
- inter_item_ids: [n_inters] 交互级别的item_id
- inter_review_embs: [n_inters, D1] 交互级别的review_emb
- item_emb: [n_items, D2] 物品级别的item_emb
- train_samples["inter_idx_seqs"]: [N, L] 交互索引序列

训练时获取信息:
    inter_idx = batch['inter_idx_seqs']          # [B, L] 交互索引
    item_ids = inter_item_ids[inter_idx]         # [B, L] 物品ID
    review_embs = inter_review_embs[inter_idx]   # [B, L, D1] review embedding (交互级别)
    item_embs = item_emb[item_ids]               # [B, L, D2] item embedding (物品级别)
"""
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Optional


class PreprocessedDataset(Dataset):
    """
    预处理数据集（统一索引设计 - 优化版）
    
    优化：DataLoader只返回索引，embedding的索引操作在GPU上完成（更快）
    """
    
    def __init__(
        self, 
        samples: Dict[str, torch.Tensor],
        inter_item_ids: torch.Tensor,
        inter_review_embs: Optional[torch.Tensor] = None,
        item_emb: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            samples: 预处理的样本
            inter_item_ids: [n_inters] 每条交互的item_id
            inter_review_embs: [n_inters, D1] 交互级别的review embedding
            item_emb: [n_items, D2] 物品级别的item embedding
        """
        self.user_ids = samples["user_ids"]
        self.inter_idx_seqs = samples["inter_idx_seqs"]
        self.seq_lengths = samples["seq_lengths"]
        self.target_idx = samples["target_idx"]
        
        # 预计算item_seq和target_id（避免每次getitem都索引）
        self.item_seqs = inter_item_ids[self.inter_idx_seqs]  # [N, L]
        self.target_ids = inter_item_ids[self.target_idx]      # [N]
        
        # 维度信息
        self.review_emb_dim = inter_review_embs.shape[1] if inter_review_embs is not None else 0
        self.item_emb_dim = item_emb.shape[1] if item_emb is not None else 0
    
    def __len__(self) -> int:
        return len(self.user_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        只返回索引和预计算的item_seq，embedding索引在模型forward中完成
        """
        return {
            "user_id": self.user_ids[idx],
            "item_seq": self.item_seqs[idx],       # [L] 物品ID序列（预计算）
            "item_length": self.seq_lengths[idx],
            "item_id": self.target_ids[idx],       # 目标物品ID（预计算）
        }


def create_dataloaders_from_preprocessed(
    data: Dict,
    train_batch_size: int = 256,
    eval_batch_size: int = 512,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    从预处理数据创建DataLoader（统一索引设计）
    
    Args:
        data: 预处理数据字典（torch.load加载的.pt文件）
        train_batch_size: 训练批次大小
        eval_batch_size: 评估批次大小
        num_workers: DataLoader工作进程数
        
    Returns:
        train_loader, valid_loader, test_loader
    """
    inter_item_ids = data["inter_item_ids"]
    inter_review_embs = data.get("inter_review_embs", None)
    item_emb = data.get("item_emb", None)
    
    # 创建数据集
    train_dataset = PreprocessedDataset(
        samples=data["train_samples"],
        inter_item_ids=inter_item_ids,
        inter_review_embs=inter_review_embs,
        item_emb=item_emb,
    )
    
    valid_dataset = PreprocessedDataset(
        samples=data["valid_samples"],
        inter_item_ids=inter_item_ids,
        inter_review_embs=inter_review_embs,
        item_emb=item_emb,
    )
    
    test_dataset = PreprocessedDataset(
        samples=data["test_samples"],
        inter_item_ids=inter_item_ids,
        inter_review_embs=inter_review_embs,
        item_emb=item_emb,
    )
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\n数据加载器创建完成:")
    print(f"  数据类型: {data['data_type']}")
    print(f"  训练样本: {len(train_dataset)}, 批次: {len(train_loader)}")
    print(f"  验证样本: {len(valid_dataset)}, 批次: {len(valid_loader)}")
    print(f"  测试样本: {len(test_dataset)}, 批次: {len(test_loader)}")
    
    print(f"  inter_item_ids: {inter_item_ids.shape} (交互级别)")
    if inter_review_embs is not None:
        print(f"  inter_review_embs: {inter_review_embs.shape} (交互级别)")
    if item_emb is not None:
        print(f"  item_emb: {item_emb.shape} (物品级别)")
    
    return train_loader, valid_loader, test_loader


def create_dataloaders(dataset, config) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建数据加载器
    
    自动检测数据集类型：
    - 如果dataset有预处理数据（_preprocessed_data），使用统一索引方式
    - 否则使用传统方式（已废弃）
    
    Args:
        dataset: SequentialDataset实例
        config: 配置对象
        
    Returns:
        train_loader, valid_loader, test_loader
    """
    # 检查是否有预处理数据
    if hasattr(dataset, '_preprocessed_data') and dataset._preprocessed_data is not None:
        return create_dataloaders_from_preprocessed(
            data=dataset._preprocessed_data,
            train_batch_size=config.get("train_batch_size", 256),
            eval_batch_size=config.get("eval_batch_size", 512),
            num_workers=config.get("num_workers", 0),
        )
    else:
        raise NotImplementedError(
            "传统数据加载方式已废弃。请使用预处理数据：\n"
            "1. 运行 python scripts/preprocess_data.py 预处理数据\n"
            "2. 在配置中设置 use_preprocessed: true"
        )
