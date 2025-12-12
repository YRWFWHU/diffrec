#!/usr/bin/env python
"""
收集实验结果并生成汇总表格
"""
import os
import yaml
import pandas as pd
from pathlib import Path
from collections import defaultdict

def collect_results(base_dir="saved"):
    """收集所有实验结果"""
    results = []
    
    for root, dirs, files in os.walk(base_dir):
        if "results.yaml" in files:
            result_path = os.path.join(root, "results.yaml")
            config_path = os.path.join(root, "config.yaml")
            
            try:
                with open(result_path, 'r') as f:
                    result = yaml.safe_load(f)
                
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)
                
                # 提取信息
                exp_name = os.path.basename(root)
                model = config.get('model', 'Unknown')
                dataset = config.get('dataset', 'Unknown')
                emb_type = config.get('embedding_type', 'id')
                data_type = config.get('data_type', 'id_only')
                
                # 测试结果
                test_result = result.get('test_result', {})
                
                results.append({
                    'Experiment': exp_name,
                    'Model': model,
                    'Dataset': dataset,
                    'Embedding': emb_type,
                    'DataType': data_type,
                    'Hit@5': test_result.get('Hit@5', 0),
                    'Hit@10': test_result.get('Hit@10', 0),
                    'Hit@20': test_result.get('Hit@20', 0),
                    'NDCG@5': test_result.get('NDCG@5', 0),
                    'NDCG@10': test_result.get('NDCG@10', 0),
                    'NDCG@20': test_result.get('NDCG@20', 0),
                    'MRR@5': test_result.get('MRR@5', 0),
                    'MRR@10': test_result.get('MRR@10', 0),
                    'MRR@20': test_result.get('MRR@20', 0),
                })
            except Exception as e:
                print(f"跳过 {root}: {e}")
    
    return pd.DataFrame(results)

def format_results(df):
    """格式化结果为报告"""
    if df.empty:
        return "没有找到实验结果"
    
    # 按Model, Dataset, Embedding排序
    df = df.sort_values(['Model', 'Dataset', 'Embedding'])
    
    # 选择关键指标
    key_metrics = ['Model', 'Dataset', 'Embedding', 'Hit@10', 'NDCG@10', 'MRR@10']
    summary = df[key_metrics].copy()
    
    # 格式化数值
    for col in ['Hit@10', 'NDCG@10', 'MRR@10']:
        summary[col] = summary[col].apply(lambda x: f"{x:.4f}")
    
    return summary

def main():
    print("=" * 60)
    print("SRframe 实验结果汇总")
    print("=" * 60)
    
    # 收集结果
    df = collect_results("saved")
    
    if df.empty:
        print("没有找到实验结果")
        return
    
    print(f"\n找到 {len(df)} 个实验结果\n")
    
    # 按类型分组
    baseline_df = df[df['Embedding'] == 'id']
    alphafuse_df = df[df['Embedding'] != 'id']
    
    # Baseline结果
    if not baseline_df.empty:
        print("\n" + "=" * 60)
        print("Baseline实验结果 (纯ID)")
        print("=" * 60)
        print(format_results(baseline_df).to_string(index=False))
    
    # AlphaFuse结果
    if not alphafuse_df.empty:
        print("\n" + "=" * 60)
        print("AlphaFuse实验结果 (语义增强)")
        print("=" * 60)
        print(format_results(alphafuse_df).to_string(index=False))
    
    # 保存完整结果
    output_path = "results_summary.csv"
    df.to_csv(output_path, index=False)
    print(f"\n完整结果已保存到: {output_path}")
    
    # 按数据集分组的最佳结果
    print("\n" + "=" * 60)
    print("各数据集最佳结果 (按NDCG@10)")
    print("=" * 60)
    
    for dataset in df['Dataset'].unique():
        ds_df = df[df['Dataset'] == dataset]
        best = ds_df.loc[ds_df['NDCG@10'].idxmax()]
        print(f"\n{dataset}:")
        print(f"  最佳模型: {best['Model']} + {best['Embedding']}")
        print(f"  NDCG@10: {best['NDCG@10']:.4f}")
        print(f"  Hit@10:  {best['Hit@10']:.4f}")

if __name__ == "__main__":
    main()





