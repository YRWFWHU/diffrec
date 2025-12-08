"""
数据集模块
支持两种模式:
1. 原始模式: 从RecBole格式文件加载
2. 预处理模式: 直接加载预处理好的.pt文件（推荐）

数据类型:
- id_only: 纯ID数据
- id_review_item: ID + review embedding + item embedding
- id_review_aspect: ID + review embedding + 11维aspect embedding
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
from tqdm import tqdm


class SequentialDataset:
    """
    序列推荐数据集
    
    支持:
    - 预处理数据加载（推荐，更快）
    - RecBole格式的.inter和.item文件加载
    - 序列数据增强
    - 预训练embedding加载
    - Leave-One-Out数据划分
    """
    
    def __init__(self, config):
        """
        初始化数据集
        
        Args:
            config: 配置对象
        """
        self.config = config
        self.dataset_name = config["dataset"]
        
        # 字段名
        self.uid_field = config.get("USER_ID_FIELD", "user_id")
        self.iid_field = config.get("ITEM_ID_FIELD", "item_id")
        self.time_field = config.get("TIME_FIELD", "timestamp")
        self.max_seq_len = config["MAX_ITEM_LIST_LENGTH"]
        
        # ID映射
        self.user2id: Dict[Any, int] = {}
        self.item2id: Dict[Any, int] = {}
        self.id2user: Dict[int, Any] = {}
        self.id2item: Dict[int, Any] = {}
        
        # 数据
        self.inter_data: Optional[pd.DataFrame] = None
        self.item_data: Optional[pd.DataFrame] = None
        self.preload_weights: Dict[str, np.ndarray] = {}
        
        # 语义特征
        self.item_emb: Optional[np.ndarray] = None  # [num_items, emb_dim]
        self.review_emb_map: Optional[Dict[Tuple[int, int], np.ndarray]] = None  # {(uid, iid): emb}
        
        # 预处理数据（如果使用预处理模式）
        self._preprocessed_data: Optional[Dict] = None
        self._train_seqs: Optional[Dict[int, List[int]]] = None
        self._valid_targets: Optional[Dict[int, int]] = None
        self._test_targets: Optional[Dict[int, int]] = None
        
        # 维度信息
        self._item_emb_dim: int = 0
        self._review_emb_dim: int = 0
        
        # 根据配置选择加载模式
        if config.get("use_preprocessed", False):
            self._load_preprocessed()
        else:
            self._load_from_raw()
    
    def _load_preprocessed(self):
        """加载预处理数据（支持统一索引格式）"""
        data_path = Path(self.config["data_path"])
        data_type = self.config.get("data_type", "id_only")
        
        # 查找预处理文件
        preprocessed_file = data_path / self.dataset_name / f"{self.dataset_name}_{data_type}.pt"
        
        if not preprocessed_file.exists():
            raise FileNotFoundError(
                f"预处理文件不存在: {preprocessed_file}\n"
                f"请先运行预处理脚本: python scripts/preprocess_data.py"
            )
        
        print(f"加载预处理数据: {preprocessed_file}")
        self._preprocessed_data = torch.load(preprocessed_file, weights_only=False)
        
        self._item_emb_dim = self._preprocessed_data["item_emb_dim"]
        self._review_emb_dim = self._preprocessed_data["review_emb_dim"]
        
        # 加载item embedding（物品级别）
        if self._preprocessed_data.get("item_emb") is not None:
            self.item_emb = self._preprocessed_data["item_emb"].numpy()
            self.preload_weights["item_emb"] = self.item_emb
        
        print(f"  数据集: {self.dataset_name}")
        print(f"  数据类型: {data_type}")
        print(f"  用户数: {self.user_num}, 物品数: {self.item_num}")
        print(f"  交互数: {self._preprocessed_data['n_inters']}")
        print(f"  训练样本: {len(self._preprocessed_data['train_samples']['user_ids'])}")
        if self.item_emb is not None:
            print(f"  物品embedding: {self.item_emb.shape}")
        if self._preprocessed_data.get("inter_review_embs") is not None:
            print(f"  Review embedding: {self._preprocessed_data['inter_review_embs'].shape}")
    
    def _load_from_raw(self):
        """从原始RecBole文件加载数据"""
        self.data_path = Path(self.config["data_path"])
        
        # 加载数据
        self._load_data()
        self._build_vocab()
        self._load_additional_features()
        self._load_preload_weights()
        
        # 加载语义特征
        self._load_semantic_features()
    
    @property
    def user_num(self) -> int:
        """用户数量（包含padding的0）"""
        if self._preprocessed_data is not None:
            return self._preprocessed_data["n_users"]
        return len(self.user2id) + 1
    
    @property
    def item_num(self) -> int:
        """物品数量（包含padding的0）"""
        if self._preprocessed_data is not None:
            return self._preprocessed_data["n_items"]
        return len(self.item2id) + 1
    
    @property
    def item_emb_dim(self) -> int:
        """物品embedding维度"""
        if self._item_emb_dim > 0:
            return self._item_emb_dim
        if self.item_emb is not None:
            return self.item_emb.shape[1]
        return 0
    
    @property
    def review_emb_dim(self) -> int:
        """Review embedding维度"""
        if self._review_emb_dim > 0:
            return self._review_emb_dim
        if self.review_emb_map:
            sample_emb = next(iter(self.review_emb_map.values()))
            return len(sample_emb)
        return 0
    
    def _get_file_path(self, suffix: str) -> Path:
        """获取数据文件路径"""
        return self.data_path / self.dataset_name / f"{self.dataset_name}.{suffix}"
    
    def _parse_header(self, header: str) -> List[Tuple[str, str]]:
        """
        解析RecBole格式的文件头
        
        格式: field_name:field_type
        支持的类型: token, float, float_seq
        """
        fields = []
        for col in header.strip().split("\t"):
            if ":" in col:
                name, ftype = col.split(":", 1)
            else:
                name, ftype = col, "token"
            fields.append((name, ftype))
        return fields
    
    def _load_inter_file(self) -> pd.DataFrame:
        """加载.inter文件"""
        file_path = self._get_file_path("inter")
        if not file_path.exists():
            raise FileNotFoundError(f"交互文件不存在: {file_path}")
        
        # 读取文件头
        with open(file_path, "r", encoding="utf-8") as f:
            header_line = f.readline()
        
        fields = self._parse_header(header_line)
        col_names = [f[0] for f in fields]
        
        # 根据load_col配置过滤列
        load_col = self.config.get("load_col", {})
        inter_cols = load_col.get("inter", col_names)
        
        # 读取数据
        df = pd.read_csv(file_path, sep="\t", skiprows=1, names=col_names)
        
        # 只保留需要的列
        keep_cols = [c for c in inter_cols if c in df.columns]
        df = df[keep_cols]
        
        return df
    
    def _load_item_file(self) -> Optional[pd.DataFrame]:
        """加载.item文件"""
        file_path = self._get_file_path("item")
        if not file_path.exists():
            return None
        
        # 读取文件头
        with open(file_path, "r", encoding="utf-8") as f:
            header_line = f.readline()
        
        fields = self._parse_header(header_line)
        col_names = [f[0] for f in fields]
        self._item_field_types = {f[0]: f[1] for f in fields}
        
        # 读取数据
        df = pd.read_csv(file_path, sep="\t", skiprows=1, names=col_names)
        
        return df
    
    def _load_additional_feat_file(self, suffix: str) -> Optional[pd.DataFrame]:
        """加载额外特征文件（如.item_emb）"""
        file_path = self._get_file_path(suffix)
        if not file_path.exists():
            return None
        
        # 读取文件头
        with open(file_path, "r", encoding="utf-8") as f:
            header_line = f.readline()
        
        fields = self._parse_header(header_line)
        col_names = [f[0] for f in fields]
        self._additional_field_types = self._additional_field_types if hasattr(self, '_additional_field_types') else {}
        for f in fields:
            self._additional_field_types[f[0]] = f[1]
        
        # 读取数据
        df = pd.read_csv(file_path, sep="\t", skiprows=1, names=col_names)
        
        return df
    
    def _load_data(self):
        """加载所有数据"""
        print(f"加载数据集: {self.dataset_name}")
        
        # 加载交互数据
        self.inter_data = self._load_inter_file()
        print(f"  交互数据: {len(self.inter_data)} 条")
        
        # 加载物品数据
        self.item_data = self._load_item_file()
        if self.item_data is not None:
            print(f"  物品数据: {len(self.item_data)} 条")
    
    def _load_additional_features(self):
        """加载额外特征文件"""
        suffixes = self.config.get("additional_feat_suffix", [])
        if not suffixes:
            return
        
        self.additional_data: Dict[str, pd.DataFrame] = {}
        for suffix in suffixes:
            df = self._load_additional_feat_file(suffix)
            if df is not None:
                self.additional_data[suffix] = df
                print(f"  额外特征 [{suffix}]: {len(df)} 条")
    
    def _build_vocab(self):
        """构建ID映射"""
        # 用户ID映射
        unique_users = self.inter_data[self.uid_field].unique()
        for idx, uid in enumerate(sorted(unique_users), start=1):
            self.user2id[uid] = idx
            self.id2user[idx] = uid
        
        # 物品ID映射
        unique_items = self.inter_data[self.iid_field].unique()
        for idx, iid in enumerate(sorted(unique_items), start=1):
            self.item2id[iid] = idx
            self.id2item[idx] = iid
        
        print(f"  用户数: {self.user_num}, 物品数: {self.item_num}")
    
    def _parse_float_seq(self, value: str) -> np.ndarray:
        """解析float_seq类型的值"""
        if pd.isna(value) or value == "":
            return np.array([])
        return np.array([float(x) for x in str(value).split()])
    
    def _load_preload_weights(self):
        """加载预训练权重"""
        preload_config = self.config.get("preload_weight")
        if not preload_config:
            return
        
        # preload_weight格式: {field_name: source_field}
        # 例如: {item_emb: item_emb} 表示从item_emb字段加载item embedding权重
        alias_of_item_id = self.config.get("alias_of_item_id", [])
        
        for target_field, source_field in preload_config.items():
            print(f"  加载预训练权重: {target_field} <- {source_field}")
            
            # 判断是物品相关还是用户相关
            # item_emb默认为物品相关
            is_item_field = (target_field == self.iid_field or 
                           target_field == "item_emb" or
                           "item" in target_field.lower() or
                           (alias_of_item_id and target_field in alias_of_item_id))
            
            # 找到包含source_field的数据源
            source_df = None
            id_field = None
            
            # 首先检查additional_data
            if hasattr(self, 'additional_data'):
                for suffix, df in self.additional_data.items():
                    if source_field in df.columns:
                        source_df = df
                        # 找到ID字段
                        for col in df.columns:
                            if col == self.iid_field or (alias_of_item_id and col in alias_of_item_id):
                                id_field = col
                                break
                        break
            
            # 然后检查item_data
            if source_df is None and self.item_data is not None:
                if source_field in self.item_data.columns:
                    source_df = self.item_data
                    id_field = self.iid_field
            
            if source_df is None:
                print(f"    警告: 找不到source字段 {source_field}")
                continue
            
            if id_field is None:
                print(f"    警告: 找不到ID字段")
                continue
            
            # 解析embedding
            embeddings = []
            id_to_emb = {}
            
            for _, row in source_df.iterrows():
                raw_id = row[id_field]
                emb = self._parse_float_seq(row[source_field])
                if len(emb) > 0:
                    id_to_emb[raw_id] = emb
            
            if not id_to_emb:
                print(f"    警告: 没有有效的embedding")
                continue
            
            # 获取embedding维度
            emb_dim = len(next(iter(id_to_emb.values())))
            
            # 构建权重矩阵（按内部ID顺序）
            if is_item_field:
                weight_matrix = np.zeros((self.item_num, emb_dim), dtype=np.float32)
                for raw_id, emb in id_to_emb.items():
                    if raw_id in self.item2id:
                        internal_id = self.item2id[raw_id]
                        weight_matrix[internal_id] = emb
            else:
                weight_matrix = np.zeros((self.user_num, emb_dim), dtype=np.float32)
                for raw_id, emb in id_to_emb.items():
                    if raw_id in self.user2id:
                        internal_id = self.user2id[raw_id]
                        weight_matrix[internal_id] = emb
            
            self.preload_weights[target_field] = weight_matrix
            print(f"    加载完成: shape={weight_matrix.shape}")
    
    def get_preload_weight(self, field: str) -> Optional[np.ndarray]:
        """获取预训练权重"""
        return self.preload_weights.get(field)
    
    def _load_semantic_features(self):
        """加载语义特征（item_emb和review_emb）"""
        # 加载item_emb
        if self.config.get("load_item_emb", False):
            self._load_item_emb()
        
        # 加载review_emb
        if self.config.get("load_review_emb", False):
            self._load_review_emb()
    
    def _load_item_emb(self):
        """从.item文件加载item_emb"""
        item_emb_field = self.config.get("item_emb_field", "item_emb")
        
        if self.item_data is None:
            print("  警告: item_data为空，无法加载item_emb")
            return
        
        if item_emb_field not in self.item_data.columns:
            print(f"  警告: item_data中没有{item_emb_field}字段")
            return
        
        print(f"  加载item_emb: {item_emb_field}")
        
        # 解析embedding
        id_to_emb = {}
        for _, row in tqdm(self.item_data.iterrows(), total=len(self.item_data), desc="解析item_emb"):
            raw_id = row[self.iid_field]
            emb = self._parse_float_seq(row[item_emb_field])
            if len(emb) > 0:
                id_to_emb[raw_id] = emb
        
        if not id_to_emb:
            print("    警告: 没有有效的item_emb")
            return
        
        # 获取embedding维度
        emb_dim = len(next(iter(id_to_emb.values())))
        self._item_emb_dim = emb_dim
        
        # 构建权重矩阵
        self.item_emb = np.zeros((self.item_num, emb_dim), dtype=np.float32)
        for raw_id, emb in id_to_emb.items():
            if raw_id in self.item2id:
                internal_id = self.item2id[raw_id]
                self.item_emb[internal_id] = emb
        
        print(f"    加载完成: shape={self.item_emb.shape}")
    
    def _load_review_emb(self):
        """从.inter文件加载review_emb"""
        review_emb_field = self.config.get("review_emb_field", "review_emb")
        
        if review_emb_field not in self.inter_data.columns:
            # 需要重新加载inter文件包含review_emb
            print(f"  加载review_emb: {review_emb_field}")
            self._load_review_emb_from_file(review_emb_field)
            return
        
        print(f"  从已加载的inter_data解析review_emb")
        self._parse_review_emb_from_dataframe(review_emb_field)
    
    def _load_review_emb_from_file(self, review_emb_field: str):
        """从文件加载review_emb（处理大文件）"""
        file_path = self._get_file_path("inter")
        
        # 读取文件头确定列索引
        with open(file_path, "r", encoding="utf-8") as f:
            header_line = f.readline()
        
        fields = self._parse_header(header_line)
        col_names = [f[0] for f in fields]
        
        if review_emb_field not in col_names:
            print(f"    警告: inter文件中没有{review_emb_field}字段")
            return
        
        # 确定需要读取的列
        uid_idx = col_names.index(self.uid_field)
        iid_idx = col_names.index(self.iid_field)
        emb_idx = col_names.index(review_emb_field)
        
        # 逐行读取（节省内存）
        self.review_emb_map = {}
        emb_dim = None
        
        with open(file_path, "r", encoding="utf-8") as f:
            f.readline()  # 跳过header
            
            for line in tqdm(f, desc="加载review_emb"):
                parts = line.strip().split("\t")
                if len(parts) <= max(uid_idx, iid_idx, emb_idx):
                    continue
                
                raw_uid = int(parts[uid_idx]) if parts[uid_idx].isdigit() else parts[uid_idx]
                raw_iid = int(parts[iid_idx]) if parts[iid_idx].isdigit() else parts[iid_idx]
                
                # 转换为内部ID
                if raw_uid not in self.user2id or raw_iid not in self.item2id:
                    continue
                
                uid = self.user2id[raw_uid]
                iid = self.item2id[raw_iid]
                
                # 解析embedding
                emb = self._parse_float_seq(parts[emb_idx])
                if len(emb) > 0:
                    self.review_emb_map[(uid, iid)] = emb
                    if emb_dim is None:
                        emb_dim = len(emb)
        
        self._review_emb_dim = emb_dim if emb_dim else 0
        print(f"    加载完成: {len(self.review_emb_map)} 条review_emb, dim={emb_dim}")
    
    def _parse_review_emb_from_dataframe(self, review_emb_field: str):
        """从DataFrame解析review_emb"""
        self.review_emb_map = {}
        emb_dim = None
        
        for _, row in tqdm(self.inter_data.iterrows(), total=len(self.inter_data), desc="解析review_emb"):
            raw_uid = row[self.uid_field]
            raw_iid = row[self.iid_field]
            
            if raw_uid not in self.user2id or raw_iid not in self.item2id:
                continue
            
            uid = self.user2id[raw_uid]
            iid = self.item2id[raw_iid]
            
            emb = self._parse_float_seq(row[review_emb_field])
            if len(emb) > 0:
                self.review_emb_map[(uid, iid)] = emb
                if emb_dim is None:
                    emb_dim = len(emb)
        
        self._review_emb_dim = emb_dim if emb_dim else 0
        print(f"    加载完成: {len(self.review_emb_map)} 条review_emb, dim={emb_dim}")
    
    def get_item_emb(self) -> Optional[np.ndarray]:
        """获取item embedding矩阵"""
        return self.item_emb
    
    def get_review_emb(self, uid: int, iid: int) -> Optional[np.ndarray]:
        """获取特定交互的review embedding"""
        if self.review_emb_map is None:
            return None
        return self.review_emb_map.get((uid, iid))
    
    def get_user_review_embs(self, uid: int, item_seq: List[int]) -> List[Optional[np.ndarray]]:
        """获取用户历史交互的review embedding列表"""
        if self.review_emb_map is None:
            return [None] * len(item_seq)
        return [self.review_emb_map.get((uid, iid)) for iid in item_seq]
    
    def build_sequences(self) -> Tuple[Dict[int, List[int]], Dict[int, int], Dict[int, int]]:
        """
        构建用户序列
        
        Returns:
            train_seqs: 训练序列 {user_id: [item_ids]}
            valid_targets: 验证目标 {user_id: item_id}
            test_targets: 测试目标 {user_id: item_id}
        """
        # 如果使用预处理数据，直接返回
        if self._train_seqs is not None:
            print(f"  训练用户: {len(self._train_seqs)}, 验证用户: {len(self._valid_targets)}, 测试用户: {len(self._test_targets)}")
            return self._train_seqs, self._valid_targets, self._test_targets
        
        # 从原始数据构建序列
        # 按用户和时间排序
        df = self.inter_data.copy()
        df["internal_uid"] = df[self.uid_field].map(self.user2id)
        df["internal_iid"] = df[self.iid_field].map(self.item2id)
        df = df.sort_values([self.uid_field, self.time_field])
        
        # 按用户分组
        user_seqs: Dict[int, List[int]] = defaultdict(list)
        for _, row in df.iterrows():
            uid = row["internal_uid"]
            iid = row["internal_iid"]
            user_seqs[uid].append(iid)
        
        # Leave-One-Out划分
        train_seqs: Dict[int, List[int]] = {}
        valid_targets: Dict[int, int] = {}
        test_targets: Dict[int, int] = {}
        
        for uid, seq in user_seqs.items():
            if len(seq) < 3:
                # 序列太短，跳过
                continue
            
            # 最后一个作为测试，倒数第二个作为验证
            test_targets[uid] = seq[-1]
            valid_targets[uid] = seq[-2]
            train_seqs[uid] = seq[:-2]
        
        print(f"  训练用户: {len(train_seqs)}, 验证用户: {len(valid_targets)}, 测试用户: {len(test_targets)}")
        
        return train_seqs, valid_targets, test_targets
    
    def __repr__(self) -> str:
        data_type = self.config.get("data_type", "raw")
        return f"SequentialDataset(name={self.dataset_name}, type={data_type}, users={self.user_num}, items={self.item_num})"
