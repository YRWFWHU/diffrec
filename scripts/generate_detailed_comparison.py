import os
import re
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from collections import defaultdict

# Root directory for logs
log_root = "/home/weiyiran/code/SRframe/saved"

# Data structure: data[model][dataset][emb_type] = {'NDCG@20': x, 'HR@20': y}
data_store = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

def parse_log_file(filepath):
    """
    Parse a single log file to extract:
    - Model
    - Dataset
    - Embedding Type
    - Best Test/Valid Metrics (NDCG@20, HR@20)
    """
    model = "Unknown"
    dataset = "Unknown"
    emb_type = "id" # default
    
    ndcg20 = 0.0
    hr20 = 0.0
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        
    # Extract Config info
    # Config:
    #   ...
    #   dataset: baby
    #   embedding_type: alphafuse
    #   model: DiffuRec
    
    m_model = re.search(r'^\s*model:\s+(\w+)', content, re.MULTILINE)
    if m_model:
        model = m_model.group(1)
        
    m_dataset = re.search(r'^\s*dataset:\s+(\w+)', content, re.MULTILINE)
    if m_dataset:
        dataset = m_dataset.group(1)
        
    m_emb = re.search(r'^\s*embedding_type:\s+(\w+)', content, re.MULTILINE)
    if m_emb:
        emb_type = m_emb.group(1)

    # Extract Results
    # Try to find "Final Results" or "测试集结果" block at the end
    # Format:
    # Hit@5: 0.0276  Hit@10: 0.0437  Hit@20: 0.0678
    # NDCG@5: 0.0180  NDCG@10: 0.0231  NDCG@20: 0.0292
    
    # We look for the LAST occurrence of these patterns, as that usually corresponds to the Test set
    # or the best validation set reported at the end.
    
    # Find all Hit@20
    hits = re.findall(r'Hit@20:\s+([\d\.]+)', content)
    ndcgs = re.findall(r'NDCG@20:\s+([\d\.]+)', content)
    
    if hits and ndcgs:
        # Take the last one reported (Test result)
        hr20 = float(hits[-1])
        ndcg20 = float(ndcgs[-1])
        return model, dataset, emb_type, ndcg20, hr20
    
    return None

# 1. Walk through directories
for root, dirs, files in os.walk(log_root):
    if "train.log" in files:
        path = os.path.join(root, "train.log")
        res = parse_log_file(path)
        if res:
            model, dataset, emb_type, ndcg, hr = res
            # Normalize names
            dataset = dataset.lower()
            emb_type = emb_type.lower()
            
            # Save
            data_store[model][dataset][emb_type] = {'NDCG@20': ndcg, 'HR@20': hr}

# 2. Generate Tables and Charts
output_md = ""
chart_dir = "/home/weiyiran/code/SRframe/results/charts_detailed"
os.makedirs(chart_dir, exist_ok=True)

models = sorted(data_store.keys())

for model in models:
    datasets = sorted(data_store[model].keys())
    for dataset in datasets:
        emb_data = data_store[model][dataset]
        if not emb_data:
            continue
            
        # Sort embeddings for consistent order
        embs = sorted(emb_data.keys())
        
        # Markdown Table
        table_md = f"### {model} on {dataset.capitalize()}\n\n"
        table_md += "| Embedding | NDCG@20 | HR@20 |\n"
        table_md += "| :--- | :--- | :--- |\n"
        
        for emb in embs:
            vals = emb_data[emb]
            table_md += f"| {emb} | {vals['NDCG@20']:.4f} | {vals['HR@20']:.4f} |\n"
        table_md += "\n"
        
        output_md += table_md
        print(table_md)
        
        # Chart
        # Only generate chart if we have more than 1 embedding or at least 1
        if len(embs) > 0:
            ndcgs = [emb_data[e]['NDCG@20'] for e in embs]
            hrs = [emb_data[e]['HR@20'] for e in embs]
            
            x = np.arange(len(embs))
            width = 0.35
            
            fig, ax = plt.subplots(figsize=(5, 3)) # Small size
            rects1 = ax.bar(x - width/2, ndcgs, width, label='NDCG@20', color='skyblue')
            rects2 = ax.bar(x + width/2, hrs, width, label='HR@20', color='lightcoral')
            
            ax.set_title(f'{model} - {dataset.capitalize()}')
            ax.set_xticks(x)
            ax.set_xticklabels(embs, rotation=45, ha='right')
            ax.legend(fontsize='small')
            
            # Add labels
            def autolabel(rects):
                for rect in rects:
                    height = rect.get_height()
                    if height > 0:
                        ax.annotate(f'{height:.3f}',
                                    xy=(rect.get_x() + rect.get_width() / 2, height),
                                    xytext=(0, 3),
                                    textcoords="offset points",
                                    ha='center', va='bottom', fontsize=6)
            autolabel(rects1)
            autolabel(rects2)
            
            plt.tight_layout()
            chart_filename = f"{model}_{dataset}_emb_comparison.png"
            chart_path = os.path.join(chart_dir, chart_filename)
            plt.savefig(chart_path, dpi=100)
            plt.close()
            
            output_md += f"![{model} {dataset}](results/charts_detailed/{chart_filename})\n\n"

# Save summary to file for checking
with open("comparison_summary.md", "w") as f:
    f.write(output_md)



