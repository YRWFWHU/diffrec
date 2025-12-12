import os
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_result(path):
    config_path = os.path.join(path, 'config.yaml')
    results_path = os.path.join(path, 'results.yaml')
    
    if not os.path.exists(config_path) or not os.path.exists(results_path):
        return None
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    with open(results_path, 'r') as f:
        results = yaml.safe_load(f)
        
    return {
        'model': config.get('model'),
        'dataset': config.get('dataset'),
        'embedding_type': config.get('embedding_type'),
        'ndcg_10': results['test_result']['NDCG@10'],
        'hit_10': results['test_result']['Hit@10'],
        'mrr_10': results['test_result']['MRR@10'],
        'path': path
    }

def analyze():
    base_dirs = ['SRframe/saved/baseline', 'SRframe/saved/alphafuse']
    data = []
    
    for base_dir in base_dirs:
        if not os.path.exists(base_dir):
            continue
        for exp_name in os.listdir(base_dir):
            exp_path = os.path.join(base_dir, exp_name)
            if os.path.isdir(exp_path):
                res = load_result(exp_path)
                if res:
                    data.append(res)
    
    if not data:
        print("No results found.")
        return

    df = pd.DataFrame(data)
    
    # Save raw data
    os.makedirs('SRframe/results', exist_ok=True)
    df.to_csv('SRframe/results/experiment_summary.csv', index=False)
    
    print("=== Experiment Summary ===")
    print(df.groupby(['model', 'dataset', 'embedding_type'])['ndcg_10'].mean().unstack())
    
    # Generate Charts
    os.makedirs('SRframe/results/charts', exist_ok=True)
    
    datasets = df['dataset'].unique()
    models = df['model'].unique()
    
    for dataset in datasets:
        dataset_df = df[df['dataset'] == dataset]
        if dataset_df.empty:
            continue
            
        plt.figure(figsize=(12, 6))
        sns.barplot(data=dataset_df, x='model', y='ndcg_10', hue='embedding_type')
        plt.title(f'NDCG@10 by Model and Embedding Type - {dataset}')
        plt.ylabel('NDCG@10')
        plt.xlabel('Model')
        plt.xticks(rotation=45)
        plt.legend(title='Embedding Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f'SRframe/results/charts/ndcg10_{dataset}.png')
        plt.close()
        
    print("\nCharts saved to SRframe/results/charts/")

if __name__ == '__main__':
    analyze()



