#!/usr/bin/env python
"""
数据预处理脚本
将RecBole格式数据预处理为三种类型的数据集，供SRframe直接加载

支持的数据类型:
1. id_only: 纯ID数据集
2. id_review_item: ID + review embedding + item embedding
3. id_review_aspect: ID + review embedding + 11维aspect embedding

支持的数据增强:
1. progressive: 渐进式增强（每个前缀预测下一个）
2. sliding_window: 滑动窗口增强（固定窗口大小）

输出格式: PyTorch .pt文件，包含预处理好的数据和元信息

输出数据结构 (采用RecBole统一索引设计):
{
    # === 元信息 ===
    "dataset_name": str,           # 数据集名称
    "data_type": str,              # 数据类型
    "augmentation": str,           # 增强方式
    "n_users": int,                # 用户数（从1开始，含padding位置0）
    "n_items": int,                # 物品数（从1开始，含padding位置0）
    "n_inters": int,               # 原始交互数（从1开始，含padding位置0）
    "max_seq_len": int,            # 最大序列长度
    "item_emb_dim": int,           # item embedding维度
    "review_emb_dim": int,         # review embedding维度
    
    # === 交互级别数据（通过交互索引查询）===
    "inter_item_ids": Tensor[M],           # [n_inters] 每条交互的item_id
    "inter_review_embs": Tensor[M, D1],    # [n_inters, review_dim] 每条交互的review_emb
    
    # === 物品级别数据（通过item_id查询）===
    "item_emb": Tensor[n_items, D2],       # [n_items, item_dim] 物品embedding矩阵
    
    # === 增强后的样本（统一使用交互索引）===
    "train_samples": {
        "user_ids": Tensor[N],             # [N] 用户ID（从1开始）
        "inter_idx_seqs": Tensor[N, L],    # [N, max_seq_len] 交互索引序列
        "seq_lengths": Tensor[N],          # [N] 实际序列长度
        "target_idx": Tensor[N],           # [N] 目标交互索引
    },
    
    # === 验证/测试样本 ===
    "valid_samples": { ... 同上 ... },
    "test_samples": { ... 同上 ... },
}

训练时通过索引获取信息:
    inter_idx = batch['inter_idx_seqs']          # [B, L] 交互索引
    item_ids = inter_item_ids[inter_idx]         # [B, L] 物品ID
    review_embs = inter_review_embs[inter_idx]   # [B, L, D1] review embedding (交互级别)
    item_embs = item_emb[item_ids]               # [B, L, D2] item embedding (物品级别)
    
    target_idx = batch['target_idx']             # [B] 目标索引
    target_ids = inter_item_ids[target_idx]      # [B] 目标物品ID
    target_item_emb = item_emb[target_ids]       # [B, D2] 目标物品embedding
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
from tqdm import tqdm


def parse_header(header: str) -> List[Tuple[str, str]]:
    """解析RecBole格式的文件头"""
    fields = []
    for col in header.strip().split("\t"):
        if ":" in col:
            name, ftype = col.split(":", 1)
        else:
            name, ftype = col, "token"
        fields.append((name, ftype))
    return fields


def parse_float_seq(value: str) -> np.ndarray:
    """解析float_seq类型的值"""
    if not value or value == "":
        return np.array([])
    return np.array([float(x) for x in str(value).split()])


class RecBoleDataProcessor:
    """RecBole数据处理器"""
    
    def __init__(
        self, 
        data_path: str, 
        dataset_name: str,
        data_type: str = "id_only",
        augmentation: str = "progressive",
        max_seq_len: int = 50,
        min_seq_len: int = 3,
        sliding_window_size: int = 10,
        uid_field: str = "user_id",
        iid_field: str = "item_id",
        time_field: str = "timestamp"
    ):
        """
        Args:
            data_path: 数据目录路径
            dataset_name: 数据集名称
            data_type: 数据类型 (id_only, id_review_item, id_review_aspect)
            augmentation: 数据增强方式 (progressive, sliding_window, none)
            max_seq_len: 最大序列长度
            min_seq_len: 最小序列长度（小于此长度的用户将被过滤）
            sliding_window_size: 滑动窗口大小（仅sliding_window模式使用）
            uid_field: 用户ID字段名
            iid_field: 物品ID字段名
            time_field: 时间戳字段名
        """
        self.data_path = Path(data_path)
        self.dataset_name = dataset_name
        self.data_type = data_type
        self.augmentation = augmentation
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.sliding_window_size = sliding_window_size
        self.uid_field = uid_field
        self.iid_field = iid_field
        self.time_field = time_field
        
        # 数据容器
        self.user2id: Dict[Any, int] = {}
        self.item2id: Dict[Any, int] = {}
        self.id2user: Dict[int, Any] = {}
        self.id2item: Dict[int, Any] = {}
        
        # 序列数据
        self.user_sequences: Dict[int, List[int]] = {}
        
        # Embedding数据
        self.item_emb: Optional[np.ndarray] = None
        self.review_emb_map: Optional[Dict[Tuple[int, int], np.ndarray]] = None
        
        # 维度信息
        self.item_emb_dim: int = 0
        self.review_emb_dim: int = 0
    
    def _get_file_path(self, suffix: str) -> Path:
        """获取数据文件路径"""
        return self.data_path / self.dataset_name / f"{self.dataset_name}.{suffix}"
    
    def _load_inter_file(self) -> List[Dict]:
        """加载.inter文件"""
        file_path = self._get_file_path("inter")
        if not file_path.exists():
            raise FileNotFoundError(f"交互文件不存在: {file_path}")
        
        # 读取文件头
        with open(file_path, "r", encoding="utf-8") as f:
            header_line = f.readline()
        
        fields = parse_header(header_line)
        col_names = [f[0] for f in fields]
        field_types = {f[0]: f[1] for f in fields}
        
        # 确定需要读取的列索引
        uid_idx = col_names.index(self.uid_field)
        iid_idx = col_names.index(self.iid_field)
        time_idx = col_names.index(self.time_field) if self.time_field in col_names else None
        review_idx = col_names.index("review_emb") if "review_emb" in col_names else None
        
        # 读取数据
        interactions = []
        with open(file_path, "r", encoding="utf-8") as f:
            f.readline()  # 跳过header
            
            for line in tqdm(f, desc="加载交互数据"):
                parts = line.strip().split("\t")
                if len(parts) <= max(uid_idx, iid_idx):
                    continue
                
                # 解析ID
                uid = int(parts[uid_idx]) if parts[uid_idx].isdigit() else parts[uid_idx]
                iid = int(parts[iid_idx]) if parts[iid_idx].isdigit() else parts[iid_idx]
                
                # 解析时间戳
                timestamp = float(parts[time_idx]) if time_idx is not None else 0.0
                
                # 解析review embedding
                review_emb = None
                if review_idx is not None and self.data_type != "id_only":
                    review_emb = parse_float_seq(parts[review_idx])
                    if len(review_emb) > 0:
                        self.review_emb_dim = len(review_emb)
                
                interactions.append({
                    "uid": uid,
                    "iid": iid,
                    "timestamp": timestamp,
                    "review_emb": review_emb
                })
        
        return interactions
    
    def _load_item_file(self) -> Dict[Any, np.ndarray]:
        """加载.item文件中的embedding"""
        file_path = self._get_file_path("item")
        if not file_path.exists():
            print(f"  物品文件不存在: {file_path}")
            return {}
        
        # 读取文件头
        with open(file_path, "r", encoding="utf-8") as f:
            header_line = f.readline()
        
        fields = parse_header(header_line)
        col_names = [f[0] for f in fields]
        
        # 确定iid字段（支持多种名称）
        iid_field = None
        for field_name in [self.iid_field, "iid", "item_id"]:
            if field_name in col_names:
                iid_field = field_name
                break
        
        if iid_field is None:
            print(f"  警告: .item文件中没有物品ID字段")
            return {}
        
        iid_idx = col_names.index(iid_field)
        
        # 根据数据类型确定embedding字段
        if self.data_type == "id_review_item":
            emb_field = "item_emb"
            if emb_field not in col_names:
                print(f"  警告: .item文件中没有{emb_field}字段")
                return {}
            emb_indices = [col_names.index(emb_field)]
            
        elif self.data_type == "id_review_aspect":
            # 11维aspect embedding: 查找所有*_emb结尾的字段（除了iid）
            aspect_fields = [
                "efficacy_painpoint_emb",
                "ingredients_formula_emb", 
                "safety_gentle_emb",
                "target_user_skin_hair_emb",
                "usage_scenario_emb",
                "sensory_experience_emb",
                "functional_design_tech_emb",
                "brand_story_credibility_emb",
                "value_price_packaging_emb",
                "social_proof_rank_emb",
                "sustainability_ethics_emb"
            ]
            emb_indices = []
            for field in aspect_fields:
                if field in col_names:
                    emb_indices.append(col_names.index(field))
            
            if not emb_indices:
                print(f"  警告: .item文件中没有aspect embedding字段")
                return {}
            print(f"  找到 {len(emb_indices)} 个aspect embedding字段")
        else:
            return {}
        
        # 读取数据
        item_embs = {}
        with open(file_path, "r", encoding="utf-8") as f:
            f.readline()  # 跳过header
            
            for line in tqdm(f, desc=f"加载item_emb"):
                parts = line.strip().split("\t")
                if len(parts) <= iid_idx:
                    continue
                
                iid = int(parts[iid_idx]) if parts[iid_idx].isdigit() else parts[iid_idx]
                
                # 拼接所有embedding字段
                all_embs = []
                for emb_idx in emb_indices:
                    if emb_idx < len(parts):
                        emb = parse_float_seq(parts[emb_idx])
                        if len(emb) > 0:
                            all_embs.append(emb)
                
                if all_embs:
                    # 拼接所有embedding
                    combined_emb = np.concatenate(all_embs)
                    item_embs[iid] = combined_emb
                    self.item_emb_dim = len(combined_emb)
        
        return item_embs
    
    def _build_vocab(self, interactions: List[Dict]):
        """构建ID映射"""
        # 收集所有用户和物品
        users = set()
        items = set()
        for inter in interactions:
            users.add(inter["uid"])
            items.add(inter["iid"])
        
        # 用户ID映射（从1开始，0留给padding）
        for idx, uid in enumerate(sorted(users), start=1):
            self.user2id[uid] = idx
            self.id2user[idx] = uid
        
        # 物品ID映射（从1开始，0留给padding）
        for idx, iid in enumerate(sorted(items), start=1):
            self.item2id[iid] = idx
            self.id2item[idx] = iid
        
        print(f"  用户数: {len(self.user2id)}, 物品数: {len(self.item2id)}")
    
    def _build_sequences(self, interactions: List[Dict]) -> Dict[int, List[int]]:
        """
        构建用户序列，采用RecBole统一索引设计
        
        所有ID从1开始，0为padding
        
        Returns:
            user_inter_idx: {uid: [inter_idx1, inter_idx2, ...]}  统一索引序列
        """
        # 按用户分组
        user_inters = defaultdict(list)
        for inter in interactions:
            uid = self.user2id[inter["uid"]]
            iid = self.item2id[inter["iid"]]
            timestamp = inter["timestamp"]
            review_emb = inter["review_emb"]
            user_inters[uid].append((iid, timestamp, review_emb))
        
        # 按时间排序，并分配全局索引
        # inter_idx=0 保留为padding，从1开始
        inter_idx = 1
        
        # 初始化padding位置
        self.inter_item_ids = [0]  # padding位置的item_id=0
        self.inter_review_embs = []
        
        # padding位置的review embedding
        if self.review_emb_dim > 0:
            self.inter_review_embs.append(np.zeros(self.review_emb_dim, dtype=np.float32))
        
        user_inter_idx = {}
        
        for uid in sorted(user_inters.keys()):
            inters = user_inters[uid]
            # 按时间戳排序
            sorted_inters = sorted(inters, key=lambda x: x[1])
            
            if len(sorted_inters) < self.min_seq_len:
                continue
            
            idx_seq = []
            
            for iid, _, review_emb in sorted_inters:
                idx_seq.append(inter_idx)
                
                # 添加item_id到全局列表（交互级别）
                self.inter_item_ids.append(iid)
                
                # 添加review_emb（交互级别）
                if self.review_emb_dim > 0:
                    if review_emb is not None and len(review_emb) > 0:
                        self.inter_review_embs.append(review_emb)
                    else:
                        self.inter_review_embs.append(np.zeros(self.review_emb_dim, dtype=np.float32))
                
                inter_idx += 1
            
            user_inter_idx[uid] = idx_seq
        
        self.n_inters = inter_idx  # 总交互数（含padding）
        print(f"  总交互数: {self.n_inters - 1} (索引从1开始)")
        
        return user_inter_idx
    
    def _build_item_emb_matrix(self, item_embs: Dict[Any, np.ndarray]):
        """构建物品embedding矩阵"""
        if not item_embs or self.item_emb_dim == 0:
            return
        
        n_items = len(self.item2id) + 1  # +1 for padding
        self.item_emb = np.zeros((n_items, self.item_emb_dim), dtype=np.float32)
        
        for raw_id, emb in item_embs.items():
            if raw_id in self.item2id:
                internal_id = self.item2id[raw_id]
                self.item_emb[internal_id] = emb
        
        print(f"  物品embedding矩阵: {self.item_emb.shape}")
    
    def _split_data(self, user_inter_idx: Dict[int, List[int]]):
        """
        Leave-One-Out数据划分（统一索引版本）
        
        Returns:
            train_idx_seqs: {uid: [idx1, idx2, ...]} 训练序列（不含验证和测试）
            valid_target_idx: {uid: idx} 验证目标索引
            test_target_idx: {uid: idx} 测试目标索引
        """
        train_idx_seqs = {}
        valid_target_idx = {}
        test_target_idx = {}
        
        for uid, indices in user_inter_idx.items():
            if len(indices) < 3:
                continue
            
            # 最后一个作为测试，倒数第二个作为验证，其余作为训练
            test_target_idx[uid] = indices[-1]
            valid_target_idx[uid] = indices[-2]
            train_idx_seqs[uid] = indices[:-2]
        
        return train_idx_seqs, valid_target_idx, test_target_idx
    
    def _pad_sequence(self, seq: List[int]) -> Tuple[List[int], int]:
        """左填充序列到max_seq_len，padding用0"""
        seq_len = min(len(seq), self.max_seq_len)
        # 截断（保留最近的）
        if len(seq) > self.max_seq_len:
            seq = seq[-self.max_seq_len:]
        # 左填充
        padded = [0] * (self.max_seq_len - len(seq)) + seq
        return padded, seq_len
    
    def _augment_progressive(
        self, 
        train_idx_seqs: Dict[int, List[int]],
    ) -> Dict[str, torch.Tensor]:
        """
        渐进式数据增强（统一索引设计）
        
        对于索引序列 [idx1, idx2, idx3, idx4]，生成样本:
        - [idx1] -> idx2
        - [idx1, idx2] -> idx3
        - [idx1, idx2, idx3] -> idx4
        
        统一使用交互索引，训练时通过索引获取item_id、review_emb、item_emb
        """
        user_ids = []
        inter_idx_seqs = []
        seq_lengths = []
        target_idx = []
        
        for uid in tqdm(train_idx_seqs.keys(), desc="渐进式增强"):
            indices = train_idx_seqs[uid]
            
            for i in range(1, len(indices)):
                hist_idx = indices[:i]
                target = indices[i]
                
                padded_idx, seq_len = self._pad_sequence(hist_idx)
                
                user_ids.append(uid)
                inter_idx_seqs.append(padded_idx)
                seq_lengths.append(seq_len)
                target_idx.append(target)
        
        return {
            "user_ids": torch.tensor(user_ids, dtype=torch.long),
            "inter_idx_seqs": torch.tensor(inter_idx_seqs, dtype=torch.long),
            "seq_lengths": torch.tensor(seq_lengths, dtype=torch.long),
            "target_idx": torch.tensor(target_idx, dtype=torch.long),
        }
    
    def _augment_sliding_window(
        self, 
        train_idx_seqs: Dict[int, List[int]],
    ) -> Dict[str, torch.Tensor]:
        """
        滑动窗口数据增强（统一索引设计）
        
        使用固定窗口大小在序列上滑动
        对于索引序列 [idx1, idx2, idx3, idx4, idx5] 且 window_size=3，生成样本:
        - [idx1, idx2, idx3] -> idx4
        - [idx2, idx3, idx4] -> idx5
        """
        user_ids = []
        inter_idx_seqs = []
        seq_lengths = []
        target_idx = []
        
        window_size = self.sliding_window_size
        
        for uid in tqdm(train_idx_seqs.keys(), desc="滑动窗口增强"):
            indices = train_idx_seqs[uid]
            
            if len(indices) <= 1:
                continue
            
            # 如果序列比窗口短，使用整个序列（类似渐进式）
            if len(indices) <= window_size:
                for i in range(1, len(indices)):
                    hist_idx = indices[:i]
                    target = indices[i]
                    padded_idx, seq_len = self._pad_sequence(hist_idx)
                    
                    user_ids.append(uid)
                    inter_idx_seqs.append(padded_idx)
                    seq_lengths.append(seq_len)
                    target_idx.append(target)
            else:
                # 滑动窗口
                for i in range(len(indices) - window_size):
                    hist_idx = indices[i:i + window_size]
                    target = indices[i + window_size]
                    padded_idx, seq_len = self._pad_sequence(hist_idx)
                    
                    user_ids.append(uid)
                    inter_idx_seqs.append(padded_idx)
                    seq_lengths.append(seq_len)
                    target_idx.append(target)
        
        return {
            "user_ids": torch.tensor(user_ids, dtype=torch.long),
            "inter_idx_seqs": torch.tensor(inter_idx_seqs, dtype=torch.long),
            "seq_lengths": torch.tensor(seq_lengths, dtype=torch.long),
            "target_idx": torch.tensor(target_idx, dtype=torch.long),
        }
    
    def _build_eval_samples(
        self,
        idx_seqs: Dict[int, List[int]],
        target_idx_dict: Dict[int, int],
    ) -> Dict[str, torch.Tensor]:
        """构建评估样本（验证/测试）- 统一索引设计"""
        user_ids = []
        inter_idx_seqs = []
        seq_lengths = []
        target_idx = []
        
        for uid, target in target_idx_dict.items():
            if uid not in idx_seqs:
                continue
            
            indices = idx_seqs[uid]
            padded_idx, seq_len = self._pad_sequence(indices)
            
            user_ids.append(uid)
            inter_idx_seqs.append(padded_idx)
            seq_lengths.append(seq_len)
            target_idx.append(target)
        
        return {
            "user_ids": torch.tensor(user_ids, dtype=torch.long),
            "inter_idx_seqs": torch.tensor(inter_idx_seqs, dtype=torch.long),
            "seq_lengths": torch.tensor(seq_lengths, dtype=torch.long),
            "target_idx": torch.tensor(target_idx, dtype=torch.long),
        }
    
    def process(self) -> Dict:
        """处理数据并返回结果（采用RecBole统一索引设计）"""
        print(f"\n处理数据集: {self.dataset_name}")
        print(f"数据类型: {self.data_type}")
        print(f"增强方式: {self.augmentation}")
        print(f"最大序列长度: {self.max_seq_len}")
        print("=" * 50)
        
        # 1. 加载交互数据
        print("\n[1/5] 加载交互数据...")
        interactions = self._load_inter_file()
        print(f"  交互数量: {len(interactions)}")
        
        # 2. 构建ID映射（从1开始，0为padding）
        print("\n[2/5] 构建ID映射...")
        self._build_vocab(interactions)
        
        # 3. 加载物品embedding（如果需要）
        if self.data_type != "id_only":
            print("\n[3/5] 加载物品embedding...")
            item_embs = self._load_item_file()
            self._build_item_emb_matrix(item_embs)  # 构建物品级别的embedding矩阵
        else:
            print("\n[3/5] 跳过（纯ID模式）...")
        
        # 4. 构建用户序列与统一索引
        print("\n[4/5] 构建用户序列与统一索引...")
        user_inter_idx = self._build_sequences(interactions)
        print(f"  有效用户数: {len(user_inter_idx)}")
        
        # 5. 数据划分
        print("\n[5/5] Leave-One-Out数据划分与增强...")
        train_idx_seqs, valid_target_idx, test_target_idx = self._split_data(user_inter_idx)
        print(f"  训练用户: {len(train_idx_seqs)}")
        print(f"  验证用户: {len(valid_target_idx)}")
        print(f"  测试用户: {len(test_target_idx)}")
        
        # 数据增强
        print(f"\n数据增强 ({self.augmentation})...")
        
        # 训练样本增强
        if self.augmentation == "progressive":
            train_samples = self._augment_progressive(train_idx_seqs)
        elif self.augmentation == "sliding_window":
            train_samples = self._augment_sliding_window(train_idx_seqs)
        else:  # none
            # 不增强：每个用户只有一个样本（历史序列[:-1] -> 最后一个）
            no_aug_idx_seqs = {uid: seq[:-1] for uid, seq in train_idx_seqs.items() if len(seq) > 1}
            no_aug_target_idx = {uid: train_idx_seqs[uid][-1] for uid in no_aug_idx_seqs}
            train_samples = self._build_eval_samples(no_aug_idx_seqs, no_aug_target_idx)
        
        print(f"  训练样本数: {len(train_samples['user_ids'])}")
        print(f"  训练inter_idx_seqs shape: {train_samples['inter_idx_seqs'].shape}")
        
        # 验证样本
        valid_samples = self._build_eval_samples(train_idx_seqs, valid_target_idx)
        print(f"  验证样本数: {len(valid_samples['user_ids'])}")
        
        # 测试样本（使用训练序列+验证目标作为历史）
        test_idx_seqs = {
            uid: train_idx_seqs[uid] + [valid_target_idx[uid]]
            for uid in test_target_idx if uid in train_idx_seqs
        }
        test_samples = self._build_eval_samples(test_idx_seqs, test_target_idx)
        print(f"  测试样本数: {len(test_samples['user_ids'])}")
        
        # 构建交互级别索引矩阵
        inter_item_ids = torch.tensor(self.inter_item_ids, dtype=torch.long)
        
        inter_review_embs = None
        if self.review_emb_dim > 0 and self.inter_review_embs:
            inter_review_embs = torch.tensor(
                np.stack(self.inter_review_embs), dtype=torch.float32
            )
        
        # 物品级别embedding矩阵
        item_emb = None
        if self.item_emb is not None:
            item_emb = torch.from_numpy(self.item_emb).float()
        
        print(f"\n索引矩阵:")
        print(f"  inter_item_ids: {inter_item_ids.shape} (交互级别)")
        if inter_review_embs is not None:
            print(f"  inter_review_embs: {inter_review_embs.shape} (交互级别)")
        if item_emb is not None:
            print(f"  item_emb: {item_emb.shape} (物品级别)")
        
        # 构建结果
        result = {
            # 元信息
            "dataset_name": self.dataset_name,
            "data_type": self.data_type,
            "augmentation": self.augmentation,
            "n_users": len(self.user2id) + 1,  # +1 for padding
            "n_items": len(self.item2id) + 1,  # +1 for padding
            "n_inters": self.n_inters,          # 原始交互数（含padding）
            "max_seq_len": self.max_seq_len,
            "item_emb_dim": self.item_emb_dim,
            "review_emb_dim": self.review_emb_dim,
            
            # 交互级别索引矩阵
            "inter_item_ids": inter_item_ids,       # [n_inters] 每条交互的item_id
            "inter_review_embs": inter_review_embs, # [n_inters, D1] 交互级别的review_emb
            
            # 物品级别embedding矩阵
            "item_emb": item_emb,                   # [n_items, D2] 物品级别的item_emb
            
            # 增强后的样本（统一使用交互索引）
            "train_samples": train_samples,
            "valid_samples": valid_samples,
            "test_samples": test_samples,
        }
        
        return result
    
    def save(self, output_path: str, result: Dict):
        """保存处理结果"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(result, output_path)
        print(f"\n数据已保存到: {output_path}")
        
        # 打印文件大小
        file_size = output_path.stat().st_size / (1024 * 1024)
        print(f"文件大小: {file_size:.2f} MB")


def process_dataset(
    input_path: str,
    output_dir: str,
    dataset_name: str,
    data_type: str,
    augmentation: str = "progressive",
    max_seq_len: int = 50,
    min_seq_len: int = 3,
    sliding_window_size: int = 10
):
    """处理单个数据集"""
    processor = RecBoleDataProcessor(
        data_path=input_path,
        dataset_name=dataset_name,
        data_type=data_type,
        augmentation=augmentation,
        max_seq_len=max_seq_len,
        min_seq_len=min_seq_len,
        sliding_window_size=sliding_window_size
    )
    
    result = processor.process()
    
    # 保存结果
    output_filename = f"{dataset_name}_{data_type}.pt"
    output_path = Path(output_dir) / dataset_name / output_filename
    processor.save(output_path, result)
    
    return result


def main():
    parser = argparse.ArgumentParser(description="数据预处理脚本")
    parser.add_argument("--input_path", type=str, required=True, help="输入数据路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--dataset", type=str, required=True, help="数据集名称")
    parser.add_argument("--data_type", type=str, default="id_only",
                       choices=["id_only", "id_review_item", "id_review_aspect"],
                       help="数据类型")
    parser.add_argument("--augmentation", type=str, default="progressive",
                       choices=["progressive", "sliding_window", "none"],
                       help="数据增强方式")
    parser.add_argument("--max_seq_len", type=int, default=50, help="最大序列长度")
    parser.add_argument("--min_seq_len", type=int, default=3, help="最小序列长度")
    parser.add_argument("--sliding_window_size", type=int, default=10, 
                       help="滑动窗口大小（仅sliding_window模式使用）")
    
    args = parser.parse_args()
    
    process_dataset(
        input_path=args.input_path,
        output_dir=args.output_dir,
        dataset_name=args.dataset,
        data_type=args.data_type,
        augmentation=args.augmentation,
        max_seq_len=args.max_seq_len,
        min_seq_len=args.min_seq_len,
        sliding_window_size=args.sliding_window_size
    )


if __name__ == "__main__":
    main()

