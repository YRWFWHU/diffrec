"""
序列推荐模型基类
"""
import torch
import torch.nn as nn
from typing import Dict, Optional
from abc import ABC, abstractmethod


class SequentialRecommender(nn.Module, ABC):
    """
    序列推荐模型基类
    
    提供:
    - 标准字段名（ITEM_SEQ, POS_ITEM_ID等）
    - 预训练embedding加载
    - 抽象方法定义
    """
    
    def __init__(self, config, dataset):
        super().__init__()
        
        self.config = config
        self.device = config["device"]
        
        # 数据集信息
        self.n_items = dataset.item_num
        self.n_users = dataset.user_num
        self.max_seq_length = config["MAX_ITEM_LIST_LENGTH"]
        
        # 标准字段名
        self.USER_ID = "user_id"
        self.ITEM_ID = config["ITEM_ID_FIELD"]
        self.ITEM_SEQ = "item_seq"
        self.ITEM_SEQ_LEN = "item_length"
        self.POS_ITEM_ID = "item_id"
        
        # 模型参数（支持embedding_size或hidden_size）
        self.embedding_size = config.get("embedding_size", config.get("hidden_size", 64))
        
        # 存储dataset引用（用于获取预训练权重）
        self._dataset = dataset
    
    def get_preload_weight(self, field: str) -> Optional[torch.Tensor]:
        """
        获取预训练权重
        
        Args:
            field: 字段名
            
        Returns:
            权重张量，如果不存在返回None
        """
        weight = self._dataset.get_preload_weight(field)
        if weight is not None:
            return torch.from_numpy(weight).float()
        return None
    
    def gather_indexes(self, output: torch.Tensor, gather_index: torch.Tensor) -> torch.Tensor:
        """
        从序列输出中收集指定位置的向量
        
        Args:
            output: [B, L, D] 序列输出
            gather_index: [B] 要收集的位置索引
            
        Returns:
            [B, D] 收集的向量
        """
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        output_tensor = output.gather(dim=1, index=gather_index)
        return output_tensor.squeeze(1)
    
    @abstractmethod
    def calculate_loss(self, interaction: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        计算训练损失
        
        Args:
            interaction: 批次数据字典
            
        Returns:
            损失值
        """
        raise NotImplementedError
    
    @abstractmethod
    def predict(self, interaction: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        预测单个目标物品的分数
        
        Args:
            interaction: 批次数据字典
            
        Returns:
            [B] 预测分数
        """
        raise NotImplementedError
    
    @abstractmethod
    def full_sort_predict(self, interaction: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        预测所有物品的分数（用于评估）
        
        Args:
            interaction: 批次数据字典
            
        Returns:
            [B, N] 所有物品的预测分数
        """
        raise NotImplementedError
