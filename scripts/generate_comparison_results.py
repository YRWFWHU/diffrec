import os
import re
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

log_dir = "/home/weiyiran/code/SRframe/logs/baseline_20251207_194100"
datasets = ["baby", "beauty", "clothing", "toys"]
models = ["DiffuRec", "DreamRec", "DiQDiff"]

results = {dataset: {model: {"NDCG@20": 0.0, "HR@20": 0.0} for model in models} for dataset in datasets}

def parse_log(filepath):
    best_epoch = -1
    best_ndcg10 = -1.0
    epoch_metrics = {} # epoch -> {ndcg20, hr20}
    
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
            
        current_epoch = -1
        current_hr20 = 0.0
        current_ndcg20 = 0.0
        
        for i, line in enumerate(lines):
            # Track epoch
            m_epoch = re.search(r'Epoch\s+(\d+)\s+\|', line)
            if m_epoch:
                current_epoch = int(m_epoch.group(1))
            
            # Track metrics in Evaluating block
            if "Valid:" in line and "Hit@20" in line:
                # Valid: Hit@5: 0.0393  Hit@10: 0.0628  Hit@20: 0.0941
                m_hr = re.search(r'Hit@20:\s+([\d\.]+)', line)
                if m_hr:
                    current_hr20 = float(m_hr.group(1))
                    
            if "NDCG@20" in line:
                # NDCG@5: 0.0256  NDCG@10: 0.0331  NDCG@20: 0.0410
                m_ndcg = re.search(r'NDCG@20:\s+([\d\.]+)', line)
                if m_ndcg:
                    current_ndcg20 = float(m_ndcg.group(1))
                
                # Store for current epoch
                if current_epoch != -1:
                    epoch_metrics[current_epoch] = {"NDCG@20": current_ndcg20, "HR@20": current_hr20}

            # Track Best
            if "Best NDCG@10" in line:
                # Best NDCG@10: 0.0331 @ Epoch 9
                m_best = re.search(r'Best NDCG@10:\s+[\d\.]+\s+@\s+Epoch\s+(\d+)', line)
                if m_best:
                    best_epoch = int(m_best.group(1))

        # Retrieve metrics for best epoch
        if best_epoch != -1 and best_epoch in epoch_metrics:
            return epoch_metrics[best_epoch]
        else:
            # Fallback: if training finished but regex missed something, or crashed before summary
            # Try to find the last "Best ... @ Epoch X" line
            return None
            
    except FileNotFoundError:
        return None

for dataset in datasets:
    for model in models:
        # Construct filename: e.g. diffurec_baby_id.log
        filename = f"{model.lower()}_{dataset}_id.log"
        filepath = os.path.join(log_dir, filename)
        
        metrics = parse_log(filepath)
        if metrics:
            results[dataset][model] = metrics
        else:
            print(f"Missing or parse error: {filename}")

# Print Tables
print("## Tables\n")
for dataset in datasets:
    print(f"### Dataset: {dataset.capitalize()}")
    print("| Model | NDCG@20 | HR@20 |")
    print("| :--- | :--- | :--- |")
    for model in models:
        val = results[dataset][model]
        print(f"| {model} | {val['NDCG@20']:.4f} | {val['HR@20']:.4f} |")
    print("\n")

# Generate Charts
chart_dir = "/home/weiyiran/code/SRframe/results/charts_comparison"
os.makedirs(chart_dir, exist_ok=True)

# 3 Charts (one for each dataset? User said "comparison charts for each dataset")
# User said "Generate three tables... generate comparison charts for each dataset"
# Wait, user said "Generate three tables, respectively comparing NDCG@20 and HR@20 of three models"
# Then "generate comparison chart for each dataset"
# So if there are 4 datasets, I should generate 4 charts.
# But user said "Generate three tables". Maybe they only care about Baby, Beauty, Toys? Or maybe metrics?
# I will generate charts for all 4 datasets if available.

for dataset in datasets:
    data = results[dataset]
    
    # Check if data exists (not all 0)
    if all(v['NDCG@20'] == 0 for v in data.values()):
        continue
        
    labels = list(data.keys())
    ndcg_vals = [data[m]['NDCG@20'] for m in labels]
    hr_vals = [data[m]['HR@20'] for m in labels]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(6, 4)) # Small size as requested
    rects1 = ax.bar(x - width/2, ndcg_vals, width, label='NDCG@20', color='skyblue')
    rects2 = ax.bar(x + width/2, hr_vals, width, label='HR@20', color='lightcoral')
    
    ax.set_ylabel('Scores')
    ax.set_title(f'Performance on {dataset.capitalize()}')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    
    # Add values on top
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
            
    autolabel(rects1)
    autolabel(rects2)
    
    fig.tight_layout()
    chart_path = os.path.join(chart_dir, f"{dataset}_comparison.png")
    plt.savefig(chart_path, dpi=100)
    print(f"Chart saved to {chart_path}")
    plt.close()



