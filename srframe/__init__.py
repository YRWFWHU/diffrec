"""
SRframe: 轻量级序列推荐框架
"""
from .config import Config
from .trainer import Trainer
from .evaluator import Evaluator

__version__ = "0.1.0"
__all__ = ["Config", "Trainer", "Evaluator"]

