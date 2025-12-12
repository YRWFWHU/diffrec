"""
Embedding模块
提供多种物品embedding方案，与模型解耦
"""
from .base import ItemEmbedding, SemanticEmbedding
from .morec import MoRecEmbedding
from .whitenrec import WhitenRecEmbedding
from .unisrec import UniSRecEmbedding
from .llminit import LLMInitEmbedding
from .rlmrec import RLMRecEmbedding
from .llmesr import LLMESREmbedding
from .alphafuse import AlphaFuseEmbedding

__all__ = [
    "ItemEmbedding",
    "SemanticEmbedding", 
    "MoRecEmbedding",
    "WhitenRecEmbedding",
    "UniSRecEmbedding",
    "LLMInitEmbedding",
    "RLMRecEmbedding",
    "LLMESREmbedding",
    "AlphaFuseEmbedding",
]

EMBEDDING_REGISTRY = {
    "id": ItemEmbedding,
    "semantic": SemanticEmbedding,
    "morec": MoRecEmbedding,
    "whitenrec": WhitenRecEmbedding,
    "unisrec": UniSRecEmbedding,
    "llminit": LLMInitEmbedding,
    "rlmrec": RLMRecEmbedding,
    "llmesr": LLMESREmbedding,
    "alphafuse": AlphaFuseEmbedding,
}


def create_embedding(embedding_type: str, **kwargs):
    """
    根据类型创建embedding模块
    
    Args:
        embedding_type: embedding类型名称
        **kwargs: 传递给embedding构造函数的参数
    
    Returns:
        embedding模块实例
    """
    if embedding_type not in EMBEDDING_REGISTRY:
        raise ValueError(f"Unknown embedding type: {embedding_type}. "
                        f"Available: {list(EMBEDDING_REGISTRY.keys())}")
    return EMBEDDING_REGISTRY[embedding_type](**kwargs)










