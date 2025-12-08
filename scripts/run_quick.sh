#!/bin/bash
# SRframe 快速启动脚本
# 用法: ./run_quick.sh [baseline|alphafuse|all] [gpu_list]
# 示例: ./run_quick.sh baseline "0,1,2"
#       ./run_quick.sh alphafuse "0"
#       ./run_quick.sh all "0,1,2"

cd /home/weiyiran/code/SRframe
source /home/weiyiran/code/.conda/bin/activate /home/weiyiran/code/.conda

MODE=${1:-baseline}
GPU_LIST=${2:-"0,1,2"}

mkdir -p saved/baseline saved/alphafuse

echo "=============================================="
echo "SRframe 快速启动"
echo "模式: $MODE"
echo "GPU: $GPU_LIST"
echo "日志: 保存到各实验的saved目录中"
echo "=============================================="

IFS=',' read -ra GPUS <<< "$GPU_LIST"
NUM_GPUS=${#GPUS[@]}

MODELS=(diffurec diqdiff dreamrec)
DATASETS=(baby beauty clothing toys)
EMBEDDINGS=(alphafuse llmesr llminit morec rlmrec unisrec whitenrec)

run_single() {
    local MODEL=$1 DATASET=$2 EMB=$3 GPU=$4 SAVE_TYPE=$5
    
    if [ "$EMB" == "id" ]; then
        DATA_CFG="configs/data/${DATASET}_id.yaml"
    else
        DATA_CFG="configs/data/${DATASET}_review_item.yaml"
    fi
    
    echo "[GPU $GPU] $MODEL + $EMB @ $DATASET"
    # 日志由run.py保存到对应的saved目录中
    nohup python run.py \
        --config configs/model/${MODEL}.yaml ${DATA_CFG} configs/embedding/${EMB}.yaml \
        --gpu $GPU --save_dir saved/$SAVE_TYPE \
        > /dev/null 2>&1 &
}

idx=0

if [ "$MODE" == "baseline" ] || [ "$MODE" == "all" ]; then
    echo ""
    echo "===== 启动Baseline实验 (${#MODELS[@]} × ${#DATASETS[@]} = $((${#MODELS[@]} * ${#DATASETS[@]}))) ====="
    for model in ${MODELS[@]}; do
        for dataset in ${DATASETS[@]}; do
            gpu=${GPUS[$((idx % NUM_GPUS))]}
            run_single $model $dataset id $gpu baseline
            ((idx++))
            sleep 1
        done
    done
    echo "Baseline: $idx 个实验已启动"
fi

if [ "$MODE" == "alphafuse" ] || [ "$MODE" == "all" ]; then
    echo ""
    echo "===== 启动AlphaFuse实验 (${#MODELS[@]} × ${#DATASETS[@]} × ${#EMBEDDINGS[@]} = $((${#MODELS[@]} * ${#DATASETS[@]} * ${#EMBEDDINGS[@]}))) ====="
    idx=0
    for model in ${MODELS[@]}; do
        for dataset in ${DATASETS[@]}; do
            for emb in ${EMBEDDINGS[@]}; do
                gpu=${GPUS[$((idx % NUM_GPUS))]}
                run_single $model $dataset $emb $gpu alphafuse
                ((idx++))
                sleep 1
            done
        done
    done
    echo "AlphaFuse: $idx 个实验已启动"
fi

echo ""
echo "=============================================="
echo "实验已在后台启动!"
echo "=============================================="
echo ""
echo "监控命令:"
echo "  watch -n 5 'nvidia-smi; echo; ps aux | grep python | grep run.py | wc -l'"
echo ""
echo "查看日志:"
echo "  tail -f saved/${MODE}/*/train.log"
echo ""
echo "等待完成:"
echo "  wait"

