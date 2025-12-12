#!/bin/bash
# 智能GPU分配脚本
# 确保每张卡显存占用不超过30GB

cd /home/weiyiran/code/SRframe
source /home/weiyiran/code/.conda/bin/activate /home/weiyiran/code/.conda

# 可用GPU列表
GPUS=(0 1 2 3 4 5 6 7)
NUM_GPUS=${#GPUS[@]}

# 每张卡的显存限制 (MB)
MAX_MEM_PER_GPU=35000

# 每个模型的估计显存占用 (MB)
declare -A MODEL_MEM
MODEL_MEM[diffurec_id]=2800
MODEL_MEM[diffurec_review]=3000
MODEL_MEM[diqdiff_id]=8500
MODEL_MEM[diqdiff_review]=9500
MODEL_MEM[dreamrec_id]=700
MODEL_MEM[dreamrec_review]=3500

# 当前每张卡的使用量
declare -A GPU_USED
for gpu in ${GPUS[@]}; do
    GPU_USED[$gpu]=0
done

# 数据集和模型
DATASETS=(baby beauty clothing toys)
MODELS=(diffurec diqdiff dreamrec)
EMB_TYPES=(alphafuse llmesr llminit morec rlmrec unisrec whitenrec)

mkdir -p saved/baseline saved/alphafuse

echo "=============================================="
echo "SRframe 智能GPU分配实验"
echo "可用GPU: ${GPUS[@]}"
echo "每卡显存限制: ${MAX_MEM_PER_GPU}MB"
echo "=============================================="

# 分配函数：找到有足够显存的GPU
find_gpu() {
    local needed=$1
    for gpu in ${GPUS[@]}; do
        local used=${GPU_USED[$gpu]}
        if (( used + needed <= MAX_MEM_PER_GPU )); then
            echo $gpu
            return 0
        fi
    done
    echo "-1"
    return 1
}

# 运行实验
run_exp() {
    local model=$1
    local dataset=$2
    local emb=$3
    local save_type=$4
    
    # 确定显存需求
    local mem_key="${model}_${emb}"
    if [ "$emb" == "id" ]; then
        mem_key="${model}_id"
    else
        mem_key="${model}_review"
    fi
    local mem_needed=${MODEL_MEM[$mem_key]}
    
    # 找可用GPU
    local gpu=$(find_gpu $mem_needed)
    
    if [ "$gpu" == "-1" ]; then
        echo "⏳ 等待GPU释放..."
        wait -n 2>/dev/null || sleep 30
        # 重置GPU使用量（简化处理）
        for g in ${GPUS[@]}; do
            GPU_USED[$g]=0
        done
        gpu=$(find_gpu $mem_needed)
    fi
    
    # 更新GPU使用量
    GPU_USED[$gpu]=$((GPU_USED[$gpu] + mem_needed))
    
    # 配置文件
    if [ "$emb" == "id" ]; then
        data_cfg="configs/data/${dataset}_id.yaml"
        emb_cfg="configs/embedding/id.yaml"
    else
        data_cfg="configs/data/${dataset}_review_item.yaml"
        emb_cfg="configs/embedding/${emb}.yaml"
    fi
    
    echo "[GPU $gpu] ${model} + ${emb} @ ${dataset} (预估${mem_needed}MB, 卡已用${GPU_USED[$gpu]}MB)"
    
    nohup python run.py \
        --config configs/model/${model}.yaml ${data_cfg} ${emb_cfg} \
        --gpu $gpu --save_dir saved/${save_type} \
        > /dev/null 2>&1 &
}

# ========== 启动实验 ==========
echo ""
echo "========== Baseline实验 (12个) =========="
for model in ${MODELS[@]}; do
    for dataset in ${DATASETS[@]}; do
        run_exp $model $dataset id baseline
        sleep 1
    done
done

echo ""
echo "========== AlphaFuse实验 (84个) =========="
for model in ${MODELS[@]}; do
    for dataset in ${DATASETS[@]}; do
        for emb in ${EMB_TYPES[@]}; do
            run_exp $model $dataset $emb alphafuse
            sleep 1
        done
    done
done

echo ""
echo "=============================================="
echo "所有实验已启动！"
echo "查看进度: ps aux | grep 'python run.py' | wc -l"
echo "查看日志: tail -f saved/baseline/*/train.log"
echo "等待完成: wait"
echo "=============================================="




