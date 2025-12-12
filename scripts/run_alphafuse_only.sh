#!/bin/bash
# 只运行 DreamRec 和 DiQDiff 的 AlphaFuse 实验 (8个)
# DreamRec: baby, beauty, clothing, toys (4个)
# DiQDiff: baby, beauty, clothing, toys (4个)

cd /home/weiyiran/code/SRframe
source ~/.bashrc
conda activate /home/weiyiran/code/.conda

mkdir -p saved/alphafuse logs

echo "=============================================="
echo "SRframe AlphaFuse 实验"
echo "DreamRec + DiQDiff 在所有数据集上"
echo "总实验数: 8 (2模型 × 4数据集)"
echo "=============================================="

GPUS=(0 1 2 4 5 6 7)
NUM_GPUS=${#GPUS[@]}
DATASETS=(baby beauty clothing toys)

run() {
    local model=$1 dataset=$2 gpu=$3
    
    data_cfg="configs/data/${dataset}_review_item.yaml"
    emb_cfg="configs/embedding/alphafuse.yaml"
    model_cfg="configs/model/${model}.yaml"
    
    echo "[GPU $gpu] ${model} + alphafuse @ ${dataset}"
    nohup python run.py \
        --config ${model_cfg} ${data_cfg} ${emb_cfg} \
        --gpu $gpu --save_dir saved/alphafuse \
        > logs/${model}_${dataset}_alphafuse.log 2>&1 &
}

# =====================================================
# 并行运行所有8个实验
# =====================================================
echo ""
echo "========== 启动 DreamRec + DiQDiff AlphaFuse 实验 (8个) =========="

idx=0

# DreamRec 实验
for dataset in ${DATASETS[@]}; do
    gpu=${GPUS[$((idx % NUM_GPUS))]}
    run dreamrec $dataset $gpu
    ((idx++))
    sleep 0.5
done

# DiQDiff 实验
for dataset in ${DATASETS[@]}; do
    gpu=${GPUS[$((idx % NUM_GPUS))]}
    run diqdiff $dataset $gpu
    ((idx++))
    sleep 0.5
done

echo ""
echo "=============================================="
echo "🚀 已启动 8 个后台实验!"
echo "=============================================="
echo ""
echo "查看日志:"
echo "  - DreamRec: tail -f logs/dreamrec_*_alphafuse.log"
echo "  - DiQDiff:  tail -f logs/diqdiff_*_alphafuse.log"
echo ""
echo "查看运行状态: ps aux | grep 'python run.py'"
echo "查看已完成实验: find saved/alphafuse -name 'results.yaml' | wc -l"



