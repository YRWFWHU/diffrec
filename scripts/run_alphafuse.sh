#!/bin/bash
# 只运行AlphaFuse实验 (84个)

cd /home/weiyiran/code/SRframe
source ~/.bashrc
conda activate /home/weiyiran/code/.conda

mkdir -p saved/alphafuse logs

echo "=============================================="
echo "SRframe AlphaFuse 实验"
echo "使用GPU: 0,1,2,4,5,6,7"
echo "总实验数: 84 (3模型 × 4数据集 × 7 embedding)"
echo "=============================================="

GPUS=(0 1 2 4 5 6 7)
NUM_GPUS=${#GPUS[@]}
DATASETS=(baby beauty clothing toys)
MODELS=(diffurec diqdiff dreamrec)
EMB_TYPES=(alphafuse llmesr llminit morec rlmrec unisrec whitenrec)

run() {
    local model=$1 dataset=$2 emb=$3 gpu=$4
    
    data_cfg="configs/data/${dataset}_review_item.yaml"
    emb_cfg="configs/embedding/${emb}.yaml"
    
    echo "[GPU $gpu] ${model} + ${emb} @ ${dataset}"
    nohup python run.py \
        --config configs/model/${model}.yaml ${data_cfg} ${emb_cfg} \
        --gpu $gpu --save_dir saved/alphafuse \
        > /dev/null 2>&1 &
}

# =====================================================
# 第一批: DiffuRec + DreamRec (56个)
# =====================================================
echo ""
echo "========== 第一批: DiffuRec + DreamRec AlphaFuse (56个) =========="

idx=0
for model in diffurec dreamrec; do
    for dataset in ${DATASETS[@]}; do
        for emb in ${EMB_TYPES[@]}; do
            gpu=${GPUS[$((idx % NUM_GPUS))]}
            run $model $dataset $emb $gpu
            ((idx++))
            sleep 0.5
        done
    done
done

echo "等待第一批完成..."
wait
echo "✅ 第一批完成!"

# =====================================================
# 第二批: DiQDiff (28个) - 显存占用较大
# =====================================================
echo ""
echo "========== 第二批: DiQDiff AlphaFuse (28个) =========="

idx=0
for dataset in ${DATASETS[@]}; do
    for emb in ${EMB_TYPES[@]}; do
        gpu=${GPUS[$((idx % NUM_GPUS))]}
        run diqdiff $dataset $emb $gpu
        ((idx++))
        sleep 0.5
    done
done

echo "等待第二批完成..."
wait
echo "✅ 第二批完成!"

# =====================================================
echo ""
echo "=============================================="
echo "🎉 所有84个AlphaFuse实验完成!"
echo "=============================================="

echo "完成的实验: $(find saved/alphafuse -name 'best_model.pth' 2>/dev/null | wc -l)"




