#!/bin/bash
# 两批实验脚本
# 第一批: Baseline + DiffuRec/DreamRec AlphaFuse
# 第二批: DiQDiff AlphaFuse

cd /home/weiyiran/code/SRframe
source ~/.bashrc
conda activate /home/weiyiran/code/.conda

mkdir -p saved/baseline saved/alphafuse logs

echo "=============================================="
echo "SRframe 两批实验"
echo "使用GPU: 0,1,2,4,5,6,7"
echo "=============================================="

GPUS=(0 1 2 4 5 6 7)
NUM_GPUS=${#GPUS[@]}
DATASETS=(baby beauty clothing toys)
EMB_TYPES=(alphafuse llmesr llminit morec rlmrec unisrec whitenrec)

run() {
    local model=$1 dataset=$2 emb=$3 gpu=$4 save_type=$5
    
    if [ "$emb" == "id" ]; then
        data_cfg="configs/data/${dataset}_id.yaml"
        emb_cfg="configs/embedding/id.yaml"
    else
        data_cfg="configs/data/${dataset}_review_item.yaml"
        emb_cfg="configs/embedding/${emb}.yaml"
    fi
    
    echo "[GPU $gpu] ${model} + ${emb} @ ${dataset}"
    nohup python run.py \
        --config configs/model/${model}.yaml ${data_cfg} ${emb_cfg} \
        --gpu $gpu --save_dir saved/${save_type} \
        > /dev/null 2>&1 &
}

# =====================================================
# 第一批: Baseline (12) + DiffuRec AlphaFuse (28) + DreamRec AlphaFuse (28) = 68个
# DiffuRec: ~3GB, DreamRec: ~3-4GB, DiQDiff: ~9GB
# =====================================================
echo ""
echo "========== 第一批 (68个实验) =========="
echo "Baseline + DiffuRec/DreamRec AlphaFuse"

idx=0

# Baseline (12个)
for model in diffurec diqdiff dreamrec; do
    for dataset in ${DATASETS[@]}; do
        gpu=${GPUS[$((idx % NUM_GPUS))]}
        run $model $dataset id $gpu baseline
        ((idx++))
        sleep 0.3
    done
done

# DiffuRec AlphaFuse (28个)
for dataset in ${DATASETS[@]}; do
    for emb in ${EMB_TYPES[@]}; do
        gpu=${GPUS[$((idx % NUM_GPUS))]}
        run diffurec $dataset $emb $gpu alphafuse
        ((idx++))
        sleep 0.3
    done
done

# DreamRec AlphaFuse (28个)
for dataset in ${DATASETS[@]}; do
    for emb in ${EMB_TYPES[@]}; do
        gpu=${GPUS[$((idx % NUM_GPUS))]}
        run dreamrec $dataset $emb $gpu alphafuse
        ((idx++))
        sleep 0.3
    done
done

echo ""
echo "第一批已启动 (68个实验)，等待完成..."
wait
echo "✅ 第一批完成!"

# =====================================================
# 第二批: DiQDiff AlphaFuse (28个)
# DiQDiff + review: ~9-10GB, 每卡放3-4个
# =====================================================
echo ""
echo "========== 第二批 (28个实验) =========="
echo "DiQDiff AlphaFuse"

idx=0
for dataset in ${DATASETS[@]}; do
    for emb in ${EMB_TYPES[@]}; do
        gpu=${GPUS[$((idx % NUM_GPUS))]}
        run diqdiff $dataset $emb $gpu alphafuse
        ((idx++))
        sleep 0.3
    done
done

echo ""
echo "第二批已启动 (28个实验)，等待完成..."
wait
echo "✅ 第二批完成!"

# =====================================================
echo ""
echo "=============================================="
echo "🎉 所有96个实验完成!"
echo "=============================================="

echo "完成的实验:"
echo "  Baseline: $(find saved/baseline -name 'best_model.pth' 2>/dev/null | wc -l)"
echo "  AlphaFuse: $(find saved/alphafuse -name 'best_model.pth' 2>/dev/null | wc -l)"




