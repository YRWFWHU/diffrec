import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from recbole.data.dataset.sequential_dataset import SequentialDataset
from recbole.config.configurator import Config


# ============================================================================
# 工具函数
# ============================================================================

def load_semantic_embeddings(dataset: SequentialDataset, scale: float = 1.0):
    """从 dataset 的 preload_weight 加载语义 embedding"""
    # RecBole 通过 preload_weight 加载的 text_emb
    try:
        text_emb = dataset.get_preload_weight('iid')  # [num_items, emb_dim]
        if text_emb is None:
            raise ValueError("Preloaded weight 'iid' is None")
        return text_emb * scale
    except Exception as e:
        raise ValueError(f"Failed to load semantic embeddings: {e}")


def compute_null_space(embeddings: np.ndarray, null_thres: float = None, null_dim: int = None, 
                       standardization: bool = True):
    """计算语义 embedding 的零空间
    
    Args:
        embeddings: 语义 embedding 矩阵 [num_items, emb_dim]
        null_thres: 奇异值阈值，小于此值的维度视为零空间
        null_dim: 直接指定零空间维度数
        standardization: 是否进行白化（标准化）
        
    Returns:
        dict: 包含 mean, U, S, nullity, projection 的字典
    """
    mean = np.mean(embeddings, axis=0)
    centered = embeddings - mean
    cov = np.cov(centered, rowvar=False)
    U, S, _ = np.linalg.svd(cov, full_matrices=False)
    
    # 确定零空间维度
    if null_thres is not None:
        indices_null = np.where(S <= null_thres)[0]
        nullity = len(indices_null)
        print(f"[Null Space] Threshold={null_thres}, Nullity={nullity}")
    elif null_dim is not None:
        nullity = null_dim
        print(f"[Null Space] Fixed nullity={nullity}")
    else:
        raise ValueError("Must specify either null_thres or null_dim")
    
    # 投影矩阵
    if standardization:
        # 白化变换：V * Λ^(-1/2)
        diag = np.sqrt(1.0 / (S + 1e-8))
        P = U @ np.diag(diag)
    else:
        P = U
    
    return {
        'mean': mean,
        'U': U,
        'S': S,
        'nullity': nullity,
        'projection': P
    }


# ============================================================================
# Embedding 类
# ============================================================================

class ItemEmbedding(nn.Module):
    """纯 ID Embedding（传统推荐系统方法）"""
    
    def __init__(self, num_items: int, embedding_dim: int):
        super().__init__()
        self.embeddings = nn.Embedding(num_items, embedding_dim, padding_idx=0)
        nn.init.normal_(self.embeddings.weight, 0, 0.02)
    
    def forward(self, item_ids):
        return self.embeddings(item_ids)
    
    @property
    def weight(self):
        return self.embeddings.weight


class SemanticInitEmbedding(nn.Module):
    """语义初始化 Embedding（用预训练语义 embedding 初始化的可训练 ID embedding）"""
    
    def __init__(self, dataset: SequentialDataset, config: Config):
        super().__init__()
        semantic_emb = load_semantic_embeddings(dataset, config.get('semantic_scale', 1.0))
        
        print(f"[SemanticInit] Loaded semantic embeddings: {semantic_emb.shape}")
        
        # 用语义 embedding 初始化，但保持可训练
        self.embeddings = nn.Embedding.from_pretrained(
            semantic_emb, 
            freeze=False,  # 可训练
            padding_idx=0
        )
    
    def forward(self, item_ids):
        return self.embeddings(item_ids)
    
    @property
    def weight(self):
        return self.embeddings.weight


class AdaptiveProjectionEmbedding(nn.Module):
    """自适应投影 Embedding (MoRec)（语义 embedding + MLP 适配器）"""
    
    def __init__(self, dataset: SequentialDataset, config: Config):
        super().__init__()
        semantic_emb = load_semantic_embeddings(dataset, config.get('semantic_scale', 1.0))
        semantic_dim = semantic_emb.size(1)
        target_dim = config['embedding_size']
        
        print(f"[AdaptiveProjection] Semantic dim={semantic_dim}, Target dim={target_dim}")
        
        # 冻结的语义 embedding
        self.semantic_embeddings = nn.Embedding.from_pretrained(
            semantic_emb, freeze=True, padding_idx=0
        )
        
        # 适配器
        self.adapter = nn.Sequential(
            nn.Linear(semantic_dim, target_dim),
            nn.GELU()
        )
    
    def forward(self, item_ids):
        semantic = self.semantic_embeddings(item_ids)
        return self.adapter(semantic)
    
    @property
    def weight(self):
        semantic = self.semantic_embeddings.weight
        return self.adapter(semantic)


class WhitenedProjectionEmbedding(nn.Module):
    """白化投影 Embedding (WhitenRec)（白化语义 embedding + MLP 适配器）"""
    
    def __init__(self, dataset: SequentialDataset, config: Config):
        super().__init__()
        semantic_emb = load_semantic_embeddings(dataset, config.get('semantic_scale', 1.0))
        
        # 白化处理
        null_space_info = compute_null_space(
            semantic_emb.cpu().numpy(),
            null_dim=config.get('null_dim', 64),
            standardization=True
        )
        
        # 投影到白化空间
        projection = torch.from_numpy(null_space_info['projection']).float()
        mean = torch.from_numpy(null_space_info['mean']).float()
        
        whitened_emb = (semantic_emb - mean) @ projection[:, :config['embedding_size']]
        
        print(f"[WhitenedProjection] Whitened embedding shape: {whitened_emb.shape}")
        
        self.semantic_embeddings = nn.Embedding.from_pretrained(
            whitened_emb, freeze=True, padding_idx=0
        )
        
        # 适配器
        self.adapter = nn.Sequential(
            nn.Linear(config['embedding_size'], config['embedding_size']),
            nn.GELU()
        )
    
    def forward(self, item_ids):
        semantic = self.semantic_embeddings(item_ids)
        return self.adapter(semantic)
    
    @property
    def weight(self):
        return self.adapter(self.semantic_embeddings.weight)


class SemanticReconEmbedding(nn.Module):
    """语义重建 Embedding (RLMRec)（ID embedding + 语义重建辅助损失）"""
    
    def __init__(self, dataset: SequentialDataset, config: Config):
        super().__init__()
        semantic_emb = load_semantic_embeddings(dataset, config.get('semantic_scale', 1.0))
        
        # 冻结的语义 embedding（用于重建损失）
        self.semantic_embeddings = nn.Embedding.from_pretrained(
            semantic_emb, freeze=True, padding_idx=0
        )
        
        # 可训练的 ID embedding
        self.id_embeddings = nn.Embedding(
            dataset.item_num, config['embedding_size'], padding_idx=0
        )
        nn.init.normal_(self.id_embeddings.weight, 0, 0.02)
        
        # 重建网络
        semantic_dim = semantic_emb.size(1)
        hidden_dim = (config['embedding_size'] + semantic_dim) // 2
        self.reconstructor = nn.Sequential(
            nn.Linear(semantic_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, config['embedding_size'])
        )
        
        print(f"[SemanticRecon] ID dim={config['embedding_size']}, Semantic dim={semantic_dim}")
    
    def forward(self, item_ids):
        return self.id_embeddings(item_ids)
    
    @property
    def weight(self):
        return self.id_embeddings.weight
    
    def reconstruction_loss(self):
        """计算语义重建损失"""
        semantic = self.semantic_embeddings.weight
        reconstructed = self.reconstructor(semantic)
        id_emb = self.id_embeddings.weight
        
        # 归一化后计算余弦相似度损失
        reconstructed = F.normalize(reconstructed, p=2, dim=-1)
        id_emb = F.normalize(id_emb, p=2, dim=-1)
        
        return 1 - (reconstructed * id_emb).sum() / id_emb.size(0)


class MoEProjectionEmbedding(nn.Module):
    """MoE 投影 Embedding (UniSRec)（语义 embedding + MoE 适配器）"""
    
    def __init__(self, dataset: SequentialDataset, config: Config):
        super().__init__()
        semantic_emb = load_semantic_embeddings(dataset, config.get('semantic_scale', 1.0))
        semantic_dim = semantic_emb.size(1)
        target_dim = config['embedding_size']
        
        self.semantic_embeddings = nn.Embedding.from_pretrained(
            semantic_emb, freeze=True, padding_idx=0
        )
        
        # 简化的 MoE（8 个专家）
        num_experts = config.get('num_experts', 8)
        self.experts = nn.ModuleList([
            nn.Linear(semantic_dim, target_dim) for _ in range(num_experts)
        ])
        self.gate = nn.Linear(semantic_dim, num_experts)
        self.dropout = nn.Dropout(config.get('moe_dropout', 0.2))
        
        print(f"[MoEProjection] Num experts={num_experts}, Semantic dim={semantic_dim}, Target dim={target_dim}")
    
    def forward(self, item_ids):
        semantic = self.semantic_embeddings(item_ids)  # [B, semantic_dim]
        
        # 门控
        gate_scores = F.softmax(self.gate(semantic), dim=-1)  # [B, num_experts]
        
        # 专家输出
        expert_outputs = torch.stack([
            expert(semantic) for expert in self.experts
        ], dim=1)  # [B, num_experts, target_dim]
        
        # 加权组合
        output = torch.einsum('be,bed->bd', gate_scores, expert_outputs)
        return self.dropout(output)
    
    @property
    def weight(self):
        semantic = self.semantic_embeddings.weight
        gate_scores = F.softmax(self.gate(semantic), dim=-1)
        expert_outputs = torch.stack([
            expert(semantic) for expert in self.experts
        ], dim=1)
        return torch.einsum('be,bed->bd', gate_scores, expert_outputs)


class AlphaFuseEmbedding(nn.Module):
    """AlphaFuse Embedding（零空间注入融合 ID 和语义 embedding）
    
    核心思想：在语义 embedding 的零空间中学习 ID embedding，避免冲突
    """
    
    def __init__(self, dataset: SequentialDataset, config: Config):
        super().__init__()
        semantic_emb = load_semantic_embeddings(dataset, config.get('semantic_scale', 1.0))
        
        # 计算零空间
        null_space_info = compute_null_space(
            semantic_emb.cpu().numpy(),
            null_thres=config.get('null_thres', None),
            null_dim=config.get('null_dim', None),
            standardization=config.get('standardization', True)
        )
        
        self.nullity = null_space_info['nullity']
        self.cover = config.get('cover', False)
        
        # 投影语义 embedding
        projection = torch.from_numpy(null_space_info['projection']).float()
        mean = torch.from_numpy(null_space_info['mean']).float()
        
        target_dim = config['embedding_size']
        if self.cover:
            # 覆盖模式：减去零空间维度
            proj_dim = target_dim - self.nullity
            print(f"[AlphaFuse] Cover mode: proj_dim={proj_dim}, nullity={self.nullity}, total={target_dim}")
        else:
            # 融合模式：保持原维度
            proj_dim = target_dim
            print(f"[AlphaFuse] Fusion mode: proj_dim={proj_dim}, nullity={self.nullity}")
        
        projected_emb = (semantic_emb - mean) @ projection[:, :proj_dim]
        
        # 冻结的语义 embedding
        self.semantic_embeddings = nn.Embedding.from_pretrained(
            projected_emb, freeze=True, padding_idx=0
        )
        
        # ID embedding（只在零空间维度）
        self.id_embeddings = nn.Embedding(
            dataset.item_num, self.nullity, padding_idx=0
        )
        
        # 初始化 ID embedding
        init_type = config.get('id_init_type', 'normal')
        if init_type == 'normal':
            nn.init.normal_(self.id_embeddings.weight, 0, 1)
        elif init_type == 'zeros':
            nn.init.zeros_(self.id_embeddings.weight)
        elif init_type == 'uniform':
            nn.init.uniform_(self.id_embeddings.weight, 0, 1)
        else:
            raise ValueError(f"Unknown id_init_type: {init_type}")
        
        print(f"[AlphaFuse] ID embedding initialized with '{init_type}'")
    
    def forward(self, item_ids):
        semantic = self.semantic_embeddings(item_ids)  # [B, proj_dim]
        id_emb = self.id_embeddings(item_ids)  # [B, nullity]
        
        if self.cover:
            # 拼接模式
            return torch.cat([semantic, id_emb], dim=-1)
        else:
            # 零空间注入模式
            fused = semantic.clone()
            fused[..., -self.nullity:] = fused[..., -self.nullity:] + id_emb
            return fused
    
    @property
    def weight(self):
        semantic = self.semantic_embeddings.weight
        id_emb = self.id_embeddings.weight
        
        if self.cover:
            return torch.cat([semantic, id_emb], dim=-1)
        else:
            fused = semantic.clone()
            fused[..., -self.nullity:] = fused[..., -self.nullity:] + id_emb
            return fused


# ============================================================================
# Builder 函数
# ============================================================================

def embedding_builder(config: Config, dataset: SequentialDataset):
    """根据配置构建相应的 Embedding 模块
    
    Args:
        config: RecBole 配置对象
        dataset: RecBole 数据集对象
        
    Returns:
        nn.Module: Embedding 模块
    """
    emb_type = config['embedding_type']
    
    print(f"[Embedding Builder] Building embedding type: {emb_type}")
    
    if emb_type == 'item':
        return ItemEmbedding(dataset.item_num, config['embedding_size'])
    
    elif emb_type == 'semantic_init':
        return SemanticInitEmbedding(dataset, config)
    
    elif emb_type == 'adaptive_projection':
        return AdaptiveProjectionEmbedding(dataset, config)
    
    elif emb_type == 'whitened_projection':
        return WhitenedProjectionEmbedding(dataset, config)
    
    elif emb_type == 'semantic_recon':
        return SemanticReconEmbedding(dataset, config)
    
    elif emb_type == 'moe_projection':
        return MoEProjectionEmbedding(dataset, config)
    
    elif emb_type == 'alphafuse':
        return AlphaFuseEmbedding(dataset, config)
    
    else:
        raise ValueError(f"Embedding type '{emb_type}' not supported. "
                         f"Available types: item, semantic_init, adaptive_projection, "
                         f"whitened_projection, semantic_recon, moe_projection, alphafuse")
