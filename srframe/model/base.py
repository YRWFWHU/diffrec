"""
序列推荐模型基类
"""
import numpy as np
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
    - 可插拔的embedding模块支持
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
        
        # Embedding模块（由子类初始化或使用create_embedding方法）
        self.item_embedding = None
    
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
    
    def get_item_semantic_weight(self) -> Optional[np.ndarray]:
        """
        获取item语义embedding（用于语义增强embedding方案）
        
        Returns:
            numpy数组，如果不存在返回None
        """
        # 优先使用item_emb
        if hasattr(self._dataset, 'item_emb') and self._dataset.item_emb is not None:
            return self._dataset.item_emb
        
        # 回退到preload_weight
        weight = self._dataset.get_preload_weight("item_emb")
        if weight is not None:
            return weight
        
        return None
    
    def create_item_embedding(self):
        """
        根据配置创建item embedding模块
        
        支持的embedding类型:
        - id: 纯ID embedding
        - semantic: 语义embedding（直接使用）
        - morec: MoRec (MLP Adapter)
        - whitenrec: WhitenRec (白化 + Adapter)
        - unisrec: UniSRec (MoE Adapter)
        - llminit: LLMInit (语义初始化的可训练embedding)
        - rlmrec: RLMRec (ID + 重建loss)
        - llmesr: LLMESR (Dual view + 对比)
        - alphafuse: AlphaFuse (Null space融合)
        """
        from ..embedding import create_embedding
        
        embedding_type = self.config.get("embedding_type", "id")
        semantic_weight = self.get_item_semantic_weight()
        
        # 基本参数
        base_kwargs = {
            "num_items": self.n_items,
            "output_dim": self.embedding_size,
        }
        
        # 根据类型添加特定参数
        if embedding_type == "id":
            # 纯ID embedding
            init_type = self.config.get("id_init_type", "normal")
            base_kwargs["embedding_dim"] = self.embedding_size
            base_kwargs["init_type"] = init_type
            
        elif embedding_type in ["semantic", "morec", "whitenrec", "unisrec", 
                                "llminit", "rlmrec", "llmesr", "alphafuse"]:
            # 需要语义embedding的方案
            if semantic_weight is None:
                raise ValueError(
                    f"Embedding type '{embedding_type}' requires semantic weight. "
                    f"Please set 'load_item_emb: true' in config."
                )
            
            base_kwargs["semantic_weight"] = semantic_weight
            base_kwargs["scale"] = self.config.get("semantic_scale", 40.0)
            
            # 方案特定参数
            if embedding_type == "unisrec":
                base_kwargs["n_experts"] = self.config.get("n_experts", 8)
                base_kwargs["dropout"] = self.config.get("moe_dropout", 0.2)
            
            elif embedding_type == "llminit":
                base_kwargs["standardization"] = self.config.get("standardization", True)
            
            elif embedding_type == "rlmrec":
                base_kwargs["alignment_type"] = self.config.get("alignment_type", "contrastive")
                base_kwargs["init_type"] = self.config.get("id_init_type", "normal")
            
            elif embedding_type == "llmesr":
                base_kwargs["init_type"] = self.config.get("id_init_type", "normal")
                base_kwargs["contrastive_temp"] = self.config.get("contrastive_temp", 1.0)
            
            elif embedding_type == "alphafuse":
                base_kwargs["null_thres"] = self.config.get("null_thres", None)
                base_kwargs["null_dim"] = self.config.get("null_dim", 64)
                base_kwargs["standardization"] = self.config.get("standardization", True)
                base_kwargs["cover"] = self.config.get("cover", False)
                base_kwargs["init_type"] = self.config.get("id_init_type", "zeros")
        else:
            raise ValueError(f"Unknown embedding type: {embedding_type}")
        
        self.item_embedding = create_embedding(embedding_type, **base_kwargs)
        
        # 更新embedding_size（某些方案可能改变维度，如LLMESR拼接）
        self.embedding_size = self.item_embedding.embedding_dim
        
        print(f"创建{embedding_type} embedding: output_dim={self.embedding_size}")
        
        return self.item_embedding
    
    def embed_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        """
        获取物品embedding
        
        Args:
            item_ids: 物品ID tensor
            
        Returns:
            embedding tensor
        """
        if self.item_embedding is None:
            raise RuntimeError("Item embedding not initialized. Call create_item_embedding() first.")
        return self.item_embedding(item_ids)
    
    def get_all_item_embeddings(self) -> torch.Tensor:
        """获取所有物品的embedding"""
        if self.item_embedding is None:
            raise RuntimeError("Item embedding not initialized.")
        return self.item_embedding.get_all_embeddings()
    
    def get_embedding_extra_loss(self) -> Dict[str, torch.Tensor]:
        """获取embedding模块的额外损失（如RLMRec的重建loss）"""
        if self.item_embedding is None:
            return {}
        return self.item_embedding.extra_loss()
    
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
