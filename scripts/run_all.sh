#!/bin/bash
# SRframe 全量实验脚本
# 分两批运行，每次选择显存最低的GPU

cd /home/weiyiran/code/SRframe
mkdir -p saved/baseline saved/alphafuse

DATASETS=(baby beauty clothing toys)
MODELS=(diffurec diqdiff dreamrec)
EMB_TYPES=(alphafuse llmesr llminit morec rlmrec unisrec whitenrec)

# 获取显存最低的GPU
get_best_gpu() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
    sort -t',' -k2 -n | head -1 | cut -d',' -f1 | tr -d ' '
}

# 运行实验
run() {
    local model=$1 dataset=$2 emb=$3 save_type=$4
    local gpu=$(get_best_gpu)
    
    if [ "$emb" == "id" ]; then
        data_cfg="configs/data/${dataset}_id.yaml"
        emb_cfg="configs/embedding/id.yaml"
    else
        data_cfg="configs/data/${dataset}_review_item.yaml"
        emb_cfg="configs/embedding/${emb}.yaml"
    fi
    
    echo "[GPU $gpu] ${model} + ${emb} @ ${dataset}"
    python run.py \
        --config configs/model/${model}.yaml ${data_cfg} ${emb_cfg} \
        --gpu $gpu --save_dir saved/${save_type} &
    sleep 2  # 等待GPU分配稳定
}

echo "=============================================="
echo "SRframe 全量实验 (分两批)"
echo "总计: 96个实验"
echo "=============================================="

# =====================================================
# 第一批: Baseline(12) + DiffuRec AlphaFuse(28) = 40个
# =====================================================
echo ""
echo "========== 第一批 (40个) =========="

# Baseline
for model in ${MODELS[@]}; do
    for dataset in ${DATASETS[@]}; do
        run $model $dataset id baseline
    done
done

# DiffuRec AlphaFuse
for dataset in ${DATASETS[@]}; do
    for emb in ${EMB_TYPES[@]}; do
        run diffurec $dataset $emb alphafuse
    done
done

echo "等待第一批完成..."
wait
echo "✅ 第一批完成!"

# =====================================================
# 第二批: DiQDiff(28) + DreamRec(28) AlphaFuse = 56个
# =====================================================
echo ""
echo "========== 第二批 (56个) =========="

for model in diqdiff dreamrec; do
    for dataset in ${DATASETS[@]}; do
        for emb in ${EMB_TYPES[@]}; do
            run $model $dataset $emb alphafuse
        done
    done
done

echo "等待第二批完成..."
wait
echo "✅ 第二批完成!"

echo ""
echo "=============================================="
echo "🎉 所有96个实验完成!"
echo "Baseline: $(find saved/baseline -name 'best_model.pth' | wc -l)"
echo "AlphaFuse: $(find saved/alphafuse -name 'best_model.pth' | wc -l)"
echo "=============================================="




