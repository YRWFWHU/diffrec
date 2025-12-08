#!/usr/bin/env python
"""
批量预处理脚本
处理所有数据集：
1. amazon_2015_recbole (baby, beauty, clothing, toys) -> id_only, id_review_item
2. aspects_recbole (beauty) -> id_only, id_review_aspect
"""
import subprocess
import sys
from pathlib import Path

# 预处理配置
CONFIGS = [
    # === amazon_2015_recbole 数据集 (ID + review_emb + item_emb) ===
    {
        "input_path": "/Data/weiyiran/processed_data/recbole/amazon_2015_recbole/5core_3rating",
        "output_dir": "/Data/weiyiran/processed_data/srframe",
        "datasets": ["baby", "beauty", "clothing", "toys"],
        "data_types": ["id_only", "id_review_item"],
    },
    # === aspects_recbole 数据集 (ID + review_emb + 11维 aspect_emb) ===
    {
        "input_path": "/Data/weiyiran/processed_data/recbole/aspects_recbole",
        "output_dir": "/Data/weiyiran/processed_data/srframe_aspects",
        "datasets": ["beauty"],
        "data_types": ["id_only", "id_review_aspect"],
    },
]

# 通用参数
AUGMENTATION = "progressive"
MAX_SEQ_LEN = 50


def run_preprocess(input_path, output_dir, dataset, data_type, augmentation, max_seq_len):
    """运行单个预处理任务"""
    cmd = [
        sys.executable,
        "scripts/preprocess_data.py",
        "--input_path", input_path,
        "--output_dir", output_dir,
        "--dataset", dataset,
        "--data_type", data_type,
        "--augmentation", augmentation,
        "--max_seq_len", str(max_seq_len),
    ]
    
    print(f"\n{'='*60}")
    print(f"处理: {dataset} ({data_type})")
    print(f"输入: {input_path}")
    print(f"输出: {output_dir}")
    print(f"{'='*60}")
    
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    return result.returncode == 0


def main():
    print("="*60)
    print("批量数据预处理")
    print("="*60)
    
    total_tasks = sum(len(c["datasets"]) * len(c["data_types"]) for c in CONFIGS)
    completed = 0
    failed = []
    
    for config in CONFIGS:
        input_path = config["input_path"]
        output_dir = config["output_dir"]
        
        for dataset in config["datasets"]:
            for data_type in config["data_types"]:
                success = run_preprocess(
                    input_path=input_path,
                    output_dir=output_dir,
                    dataset=dataset,
                    data_type=data_type,
                    augmentation=AUGMENTATION,
                    max_seq_len=MAX_SEQ_LEN,
                )
                
                if success:
                    completed += 1
                    print(f"✅ 完成 ({completed}/{total_tasks})")
                else:
                    failed.append(f"{dataset}_{data_type}")
                    print(f"❌ 失败: {dataset}_{data_type}")
    
    print("\n" + "="*60)
    print("处理完成汇总")
    print("="*60)
    print(f"成功: {completed}/{total_tasks}")
    if failed:
        print(f"失败: {failed}")
    else:
        print("所有任务完成！")


if __name__ == "__main__":
    main()
