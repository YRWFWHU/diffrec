"""
配置管理模块
简化版Config，支持YAML配置文件和字典式访问
"""
import yaml
from typing import Any, Dict, List, Optional
from pathlib import Path


class Config:
    """
    配置管理类
    
    支持:
    - YAML配置文件加载
    - 多配置文件合并（后加载的覆盖先加载的）
    - 字典式访问 config["key"]
    - 属性式访问 config.key
    """
    
    # 默认配置
    _defaults = {
        # 设备
        "device": "cuda",
        "seed": 2024,
        
        # 数据
        "data_path": "./data",
        "dataset": "beauty",
        "MAX_ITEM_LIST_LENGTH": 50,
        "USER_ID_FIELD": "user_id",
        "ITEM_ID_FIELD": "item_id",
        "TIME_FIELD": "timestamp",
        "LIST_SUFFIX": "_list",
        "ITEM_LIST_LENGTH_FIELD": "item_length",
        
        # 训练
        "epochs": 100,
        "train_batch_size": 256,
        "eval_batch_size": 512,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "learner": "adam",
        
        # 评估
        "eval_step": 1,
        "stopping_step": 10,
        "valid_metric": "NDCG@10",
        "metrics": ["Hit", "NDCG", "MRR"],
        "topk": [5, 10, 20],
        
        # 模型
        "embedding_size": 64,
        "dropout": 0.1,
        
        # 数据划分
        "eval_args": {
            "split": {"LS": "valid_and_test"},
            "group_by": "user",
            "order": "TO",
            "mode": "full"
        },
        
        # 预加载权重
        "preload_weight": None,
        "additional_feat_suffix": None,
        "alias_of_item_id": None,
    }
    
    def __init__(
        self, 
        config_file_list: Optional[List[str]] = None,
        config_dict: Optional[Dict[str, Any]] = None
    ):
        """
        初始化配置
        
        Args:
            config_file_list: YAML配置文件路径列表，按顺序加载并合并
            config_dict: 额外的配置字典，优先级最高
        """
        # 从默认配置开始
        self._config = dict(self._defaults)
        
        # 加载配置文件
        if config_file_list:
            for config_file in config_file_list:
                self._load_yaml(config_file)
        
        # 应用额外配置
        if config_dict:
            self._update_config(config_dict)
        
        # 后处理
        self._post_process()
    
    def _load_yaml(self, file_path: str):
        """加载YAML配置文件"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"配置文件不存在: {file_path}")
        
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        
        if config:
            self._update_config(config)
    
    def _update_config(self, config: Dict[str, Any]):
        """递归更新配置"""
        for key, value in config.items():
            if isinstance(value, dict) and key in self._config and isinstance(self._config[key], dict):
                self._config[key].update(value)
            else:
                self._config[key] = value
    
    def _post_process(self):
        """配置后处理"""
        import torch
        
        # 设备处理
        device = self._config.get("device", "cuda")
        if device == "cuda" and not torch.cuda.is_available():
            print("警告: CUDA不可用，使用CPU")
            self._config["device"] = "cpu"
        
        # GPU ID处理
        gpu_id = self._config.get("gpu_id", self._config.get("gpu_ids", None))
        if gpu_id is not None and self._config["device"] == "cuda":
            if isinstance(gpu_id, int):
                self._config["device"] = f"cuda:{gpu_id}"
            elif isinstance(gpu_id, (list, tuple)) and len(gpu_id) > 0:
                self._config["device"] = f"cuda:{gpu_id[0]}"
        
        # 确保列表类型
        for key in ["metrics", "topk"]:
            if key in self._config and not isinstance(self._config[key], list):
                self._config[key] = [self._config[key]]
        
        # additional_feat_suffix处理
        suffix = self._config.get("additional_feat_suffix")
        if suffix is not None and isinstance(suffix, str):
            self._config["additional_feat_suffix"] = [suffix]
        
        # alias_of_item_id处理
        alias = self._config.get("alias_of_item_id")
        if alias is not None and isinstance(alias, str):
            self._config["alias_of_item_id"] = [alias]
    
    def __getitem__(self, key: str) -> Any:
        """字典式访问"""
        return self._config.get(key)
    
    def __setitem__(self, key: str, value: Any):
        """字典式设置"""
        self._config[key] = value
    
    def __getattr__(self, key: str) -> Any:
        """属性式访问"""
        if key.startswith("_"):
            return super().__getattribute__(key)
        return self._config.get(key)
    
    def __contains__(self, key: str) -> bool:
        """in 操作符支持"""
        return key in self._config
    
    def get(self, key: str, default: Any = None) -> Any:
        """安全获取配置值"""
        return self._config.get(key, default)
    
    def __repr__(self) -> str:
        """配置信息字符串"""
        lines = ["Config:"]
        for key, value in sorted(self._config.items()):
            lines.append(f"  {key}: {value}")
        return "\n".join(lines)

