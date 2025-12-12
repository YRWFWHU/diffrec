#!/bin/bash
# SRframe 智能并行实验脚本
# 根据当前GPU占用情况自动分配实验到可用GPU

cd /home/weiyiran/code/SRframe
source /home/weiyiran/code/.conda/bin/activate /home/weiyiran/code/.conda

# 配置
MAX_PARALLEL_PER_GPU=2  # 每个GPU最多同时运行的实验数
mkdir -p saved/baseline saved/alphafuse

echo "=============================================="
echo "SRframe 智能并行实验"
echo "日志: 保存到各实验的saved目录中"
echo "=============================================="

# 获取可用GPU（使用率<50%的GPU）
get_available_gpus() {
    nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | \
    awk -F', ' '$2 < 50 {print $1}'
}

# 获取GPU显存使用情况
get_gpu_memory() {
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | \
    awk -F', ' '{free=$3-$2; print $1":"free}' | sort -t: -k2 -rn
}

echo ""
echo "检查GPU状态..."
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
echo ""

# 可用GPU列表（显存空闲>30GB且使用率<50%）
AVAILABLE_GPUS=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | \
    awk -F', ' '$2 > 30000 && $3 < 50 {print $1}' | tr '\n' ' ')

if [ -z "$AVAILABLE_GPUS" ]; then
    echo "警告: 没有找到足够空闲的GPU (需要>30GB显存且<50%使用率)"
    echo "使用GPU 0, 1, 2..."
    AVAILABLE_GPUS="0 1 2"
fi

echo "使用GPU: $AVAILABLE_GPUS"
GPUS=($AVAILABLE_GPUS)
NUM_GPUS=${#GPUS[@]}

# =====================================================
# 实验列表
# =====================================================
MODELS=(diffurec diqdiff dreamrec)
DATASETS=(baby beauty clothing toys)
EMBEDDINGS=(alphafuse llmesr llminit morec rlmrec unisrec whitenrec)

# =====================================================
# 运行单个实验
# =====================================================
run_experiment() {
    local MODEL=$1
    local DATASET=$2
    local EMB=$3
    local GPU=$4
    local EXP_TYPE=$5
    
    local SAVE_DIR="saved/${EXP_TYPE}"
    
    if [ "$EMB" == "id" ]; then
        local DATA_CONFIG="configs/data/${DATASET}_id.yaml"
    else
        local DATA_CONFIG="configs/data/${DATASET}_review_item.yaml"
    fi
    
    echo "[$(date +%H:%M:%S)] 启动: $MODEL + $EMB on $DATASET (GPU $GPU)"
    
    # 日志由run.py保存到对应的saved目录中
    python run.py \
        --config configs/model/${MODEL}.yaml ${DATA_CONFIG} configs/embedding/${EMB}.yaml \
        --gpu $GPU \
        --save_dir $SAVE_DIR
    
    echo "[$(date +%H:%M:%S)] 完成: $MODEL + $EMB on $DATASET"
}

export -f run_experiment

# =====================================================
# 生成实验任务列表
# =====================================================
TASK_FILE="/tmp/srframe_tasks_$$.txt"
> $TASK_FILE

# Baseline实验
for model in ${MODELS[@]}; do
    for dataset in ${DATASETS[@]}; do
        echo "$model $dataset id baseline" >> $TASK_FILE
    done
done

# AlphaFuse实验
for model in ${MODELS[@]}; do
    for dataset in ${DATASETS[@]}; do
        for emb in ${EMBEDDINGS[@]}; do
            echo "$model $dataset $emb alphafuse" >> $TASK_FILE
        done
    done
done

TOTAL_TASKS=$(wc -l < $TASK_FILE)
echo ""
echo "总计 $TOTAL_TASKS 个实验"
echo "使用 $NUM_GPUS 个GPU并行执行"
echo ""

# =====================================================
# 并行执行
# =====================================================
# 使用GNU parallel或简单轮询

exp_idx=0
pids=()

while IFS=' ' read -r model dataset emb exp_type; do
    # 轮询分配GPU
    gpu_idx=$((exp_idx % NUM_GPUS))
    gpu=${GPUS[$gpu_idx]}
    
    # 启动实验
    run_experiment $model $dataset $emb $gpu $exp_type &
    pids+=($!)
    
    ((exp_idx++))
    
    # 每NUM_GPUS个实验等待一批完成
    if [ $((exp_idx % NUM_GPUS)) -eq 0 ]; then
        echo "[$(date +%H:%M:%S)] 等待当前批次完成... ($exp_idx / $TOTAL_TASKS)"
        for pid in ${pids[@]}; do
            wait $pid
        done
        pids=()
    fi
    
    # 短暂延迟避免同时启动
    sleep 1
    
done < $TASK_FILE

# 等待最后一批
for pid in ${pids[@]}; do
    wait $pid
done

echo ""
echo "=============================================="
echo "所有实验完成!"
echo "=============================================="
echo "结果目录: saved/baseline/, saved/alphafuse/"
echo "日志: 保存到各实验的saved目录中"
echo ""

# 汇总结果
echo "实验结果汇总:"
echo "----------------------------------------------"
find saved/ -name "results.yaml" -mmin -60 -exec echo "文件: {}" \; -exec cat {} \; -exec echo "" \;

