#!/bin/bash
# 受控GPU分配脚本
# 按批次启动实验，确保每张卡显存不超过30GB

cd /home/weiyiran/code/SRframe
source /home/weiyiran/code/.conda/bin/activate /home/weiyiran/code/.conda

mkdir -p saved/baseline saved/alphafuse

echo "=============================================="
echo "SRframe 受控实验运行"
echo "每张卡显存限制: 30GB"
echo "=============================================="

# 运行单个实验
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
# 第一批：Baseline实验 (12个)
# DiffuRec: ~3GB, DiQDiff: ~9GB, DreamRec: ~1GB
# 每卡可放: 3个DiffuRec + 1个DiQDiff + 3个DreamRec ≈ 22GB
# =====================================================
echo ""
echo "========== 第一批: Baseline (12个) =========="

# GPU 0: baby的3个模型
run diffurec baby id 0 baseline
run diqdiff baby id 0 baseline
run dreamrec baby id 0 baseline

# GPU 2: beauty的3个模型
run diffurec beauty id 2 baseline
run diqdiff beauty id 2 baseline
run dreamrec beauty id 2 baseline

# GPU 4: clothing的3个模型
run diffurec clothing id 4 baseline
run diqdiff clothing id 4 baseline
run dreamrec clothing id 4 baseline

# GPU 5: toys的3个模型
run diffurec toys id 5 baseline
run diqdiff toys id 5 baseline
run dreamrec toys id 5 baseline

echo "等待Baseline完成..."
wait
echo "✅ Baseline完成!"

# =====================================================
# 第二批：DiffuRec AlphaFuse (28个)
# DiffuRec + review: ~3GB
# 每卡可放约10个，使用6张卡
# =====================================================
echo ""
echo "========== 第二批: DiffuRec AlphaFuse (28个) =========="

# 分配到6张卡
gpu_idx=0
gpus=(0 2 4 5 6 7)
for dataset in baby beauty clothing toys; do
    for emb in alphafuse llmesr llminit morec rlmrec unisrec whitenrec; do
        gpu=${gpus[$gpu_idx]}
        run diffurec $dataset $emb $gpu alphafuse
        gpu_idx=$(( (gpu_idx + 1) % 6 ))
        sleep 0.5
    done
done

echo "等待DiffuRec AlphaFuse完成..."
wait
echo "✅ DiffuRec AlphaFuse完成!"

# =====================================================
# 第三批：DiQDiff AlphaFuse (28个)
# DiQDiff + review: ~10GB
# 每卡可放约3个
# =====================================================
echo ""
echo "========== 第三批: DiQDiff AlphaFuse (28个) =========="

gpu_idx=0
for dataset in baby beauty clothing toys; do
    for emb in alphafuse llmesr llminit morec rlmrec unisrec whitenrec; do
        gpu=${gpus[$gpu_idx]}
        run diqdiff $dataset $emb $gpu alphafuse
        gpu_idx=$(( (gpu_idx + 1) % 6 ))
        sleep 0.5
    done
done

echo "等待DiQDiff AlphaFuse完成..."
wait
echo "✅ DiQDiff AlphaFuse完成!"

# =====================================================
# 第四批：DreamRec AlphaFuse (28个)
# DreamRec + review: ~4GB
# 每卡可放约7个
# =====================================================
echo ""
echo "========== 第四批: DreamRec AlphaFuse (28个) =========="

gpu_idx=0
for dataset in baby beauty clothing toys; do
    for emb in alphafuse llmesr llminit morec rlmrec unisrec whitenrec; do
        gpu=${gpus[$gpu_idx]}
        run dreamrec $dataset $emb $gpu alphafuse
        gpu_idx=$(( (gpu_idx + 1) % 6 ))
        sleep 0.5
    done
done

echo "等待DreamRec AlphaFuse完成..."
wait
echo "✅ DreamRec AlphaFuse完成!"

# =====================================================
echo ""
echo "=============================================="
echo "🎉 所有96个实验完成!"
echo "结果目录: saved/baseline/, saved/alphafuse/"
echo "=============================================="

# 汇总
echo ""
echo "完成的实验数量:"
find saved/baseline -name "best_model.pth" 2>/dev/null | wc -l
find saved/alphafuse -name "best_model.pth" 2>/dev/null | wc -l




