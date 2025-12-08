#!/bin/bash
# SRframe 批量实验脚本
# 根据显卡占用情况分配实验

cd /home/weiyiran/code/SRframe
source /home/weiyiran/code/.conda/bin/activate /home/weiyiran/code/.conda

mkdir -p saved/baseline saved/alphafuse

echo "=============================================="
echo "SRframe 批量实验"
echo "日志: 保存到各实验的saved目录中"
echo "=============================================="

# =====================================================
# 第一部分：Baseline实验（纯ID）
# 3个模型 × 4个数据集 = 12个实验
# =====================================================
echo ""
echo "========== 第一部分: Baseline实验 (纯ID) =========="

# Baseline实验函数
run_baseline() {
    MODEL=$1
    DATASET=$2
    GPU=$3
    
    echo "[Baseline] $MODEL on $DATASET (GPU $GPU)"
    nohup python run.py \
        --config configs/model/${MODEL}.yaml configs/data/${DATASET}_id.yaml configs/embedding/id.yaml \
        --gpu $GPU \
        --save_dir saved/baseline \
        > /dev/null 2>&1 &
}

# =====================================================
# 第二部分：AlphaFuse实验
# 3个模型 × 4个数据集 × 7个embedding = 84个实验
# =====================================================
run_alphafuse() {
    MODEL=$1
    DATASET=$2
    EMB=$3
    GPU=$4
    
    echo "[AlphaFuse] $MODEL + $EMB on $DATASET (GPU $GPU)"
    nohup python run.py \
        --config configs/model/${MODEL}.yaml configs/data/${DATASET}_review_item.yaml configs/embedding/${EMB}.yaml \
        --gpu $GPU \
        --save_dir saved/alphafuse \
        > /dev/null 2>&1 &
}

# =====================================================
# 实验分配
# GPU 0: 空闲 (49GB) - 主要实验卡
# GPU 1: 部分占用 (29GB可用)
# GPU 2: 部分占用 (37GB可用)
# =====================================================

MODELS=(diffurec diqdiff dreamrec)
DATASETS=(baby beauty clothing toys)
EMBEDDINGS=(alphafuse llmesr llminit morec rlmrec unisrec whitenrec)

# 定义GPU数组（使用空闲GPU）
GPUS=(0 1 2)
NUM_GPUS=${#GPUS[@]}

# =====================================================
# 运行Baseline实验
# =====================================================
echo ""
echo "开始Baseline实验..."

exp_idx=0
for model in ${MODELS[@]}; do
    for dataset in ${DATASETS[@]}; do
        gpu_idx=$((exp_idx % NUM_GPUS))
        gpu=${GPUS[$gpu_idx]}
        run_baseline $model $dataset $gpu
        ((exp_idx++))
        
        # 每启动一个实验等待2秒，避免同时加载数据
        sleep 2
    done
done

echo "Baseline实验已启动 ($exp_idx 个实验)"
echo "等待Baseline实验完成..."

# 等待所有后台任务完成
wait

echo "Baseline实验完成!"

# =====================================================
# 运行AlphaFuse实验
# =====================================================
echo ""
echo "开始AlphaFuse实验..."

exp_idx=0
for model in ${MODELS[@]}; do
    for dataset in ${DATASETS[@]}; do
        for emb in ${EMBEDDINGS[@]}; do
            gpu_idx=$((exp_idx % NUM_GPUS))
            gpu=${GPUS[$gpu_idx]}
            run_alphafuse $model $dataset $emb $gpu
            ((exp_idx++))
            
            # 每启动一个实验等待2秒
            sleep 2
        done
    done
done

echo "AlphaFuse实验已启动 ($exp_idx 个实验)"
echo "等待AlphaFuse实验完成..."

wait

echo ""
echo "=============================================="
echo "所有实验完成!"
echo "结果保存在: saved/"
echo "日志保存在: saved/*/train.log"
echo "=============================================="


