"""
数据加载器模块
实现序列数据增强和批量采样
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional


class SequenceDataset(Dataset):
    """
    序列数据集（用于训练）
    
    实现序列数据增强：将用户序列转换为 <seq> | target 格式
    """
    
    def __init__(
        self, 
        user_seqs: Dict[int, List[int]], 
        max_seq_len: int,
        mode: str = "train"
    ):
        """
        Args:
            user_seqs: 用户序列 {user_id: [item_ids]}
            max_seq_len: 最大序列长度
            mode: 模式 ("train" 或 "augment")
        """
        self.max_seq_len = max_seq_len
        self.mode = mode
        
        # 数据增强：将每个用户序列展开为多个训练样本
        self.samples: List[Tuple[int, List[int], int]] = []
        
        for uid, seq in user_seqs.items():
            if mode == "train":
                # 训练模式：使用完整序列，每次预测下一个
                for i in range(1, len(seq)):
                    hist = seq[:i]
                    target = seq[i]
                    self.samples.append((uid, hist, target))
            else:
                # 评估模式：只使用最后一个样本
                if len(seq) >= 1:
                    self.samples.append((uid, seq, -1))  # target由外部提供
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        uid, hist, target = self.samples[idx]
        
        # 截断序列
        if len(hist) > self.max_seq_len:
            hist = hist[-self.max_seq_len:]
        
        # 填充序列
        seq_len = len(hist)
        padded_seq = [0] * (self.max_seq_len - seq_len) + hist
        
        return {
            "user_id": torch.tensor(uid, dtype=torch.long),
            "item_seq": torch.tensor(padded_seq, dtype=torch.long),
            "item_length": torch.tensor(seq_len, dtype=torch.long),
            "item_id": torch.tensor(target, dtype=torch.long),
        }


class EvalDataset(Dataset):
    """
    评估数据集
    
    用于验证和测试，每个用户只有一个样本
    """
    
    def __init__(
        self, 
        user_seqs: Dict[int, List[int]], 
        targets: Dict[int, int],
        max_seq_len: int
    ):
        """
        Args:
            user_seqs: 训练序列 {user_id: [item_ids]}
            targets: 目标物品 {user_id: item_id}
            max_seq_len: 最大序列长度
        """
        self.max_seq_len = max_seq_len
        self.samples: List[Tuple[int, List[int], int]] = []
        
        for uid, target in targets.items():
            if uid in user_seqs:
                seq = user_seqs[uid]
                self.samples.append((uid, seq, target))
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        uid, hist, target = self.samples[idx]
        
        # 截断序列
        if len(hist) > self.max_seq_len:
            hist = hist[-self.max_seq_len:]
        
        # 填充序列
        seq_len = len(hist)
        padded_seq = [0] * (self.max_seq_len - seq_len) + hist
        
        return {
            "user_id": torch.tensor(uid, dtype=torch.long),
            "item_seq": torch.tensor(padded_seq, dtype=torch.long),
            "item_length": torch.tensor(seq_len, dtype=torch.long),
            "item_id": torch.tensor(target, dtype=torch.long),
        }


def create_dataloaders(
    dataset,
    config
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建训练、验证、测试数据加载器
    
    Args:
        dataset: SequentialDataset实例
        config: 配置对象
        
    Returns:
        train_loader, valid_loader, test_loader
    """
    max_seq_len = config["MAX_ITEM_LIST_LENGTH"]
    train_batch_size = config["train_batch_size"]
    eval_batch_size = config["eval_batch_size"]
    
    # 构建序列
    train_seqs, valid_targets, test_targets = dataset.build_sequences()
    
    # 创建数据集
    train_dataset = SequenceDataset(train_seqs, max_seq_len, mode="train")
    
    # 验证和测试需要使用训练序列 + 验证目标（用于验证）或训练序列 + 验证目标（用于测试）
    valid_seqs = {uid: train_seqs[uid] for uid in valid_targets if uid in train_seqs}
    test_seqs = {uid: train_seqs[uid] + [valid_targets[uid]] for uid in test_targets if uid in train_seqs}
    
    valid_dataset = EvalDataset(valid_seqs, valid_targets, max_seq_len)
    test_dataset = EvalDataset(test_seqs, test_targets, max_seq_len)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"数据加载器创建完成:")
    print(f"  训练样本: {len(train_dataset)}, 批次: {len(train_loader)}")
    print(f"  验证样本: {len(valid_dataset)}, 批次: {len(valid_loader)}")
    print(f"  测试样本: {len(test_dataset)}, 批次: {len(test_loader)}")
    
    return train_loader, valid_loader, test_loader

