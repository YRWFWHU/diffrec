#!/bin/bash
# SRframe 分批实验脚本
# 将实验分配到3个GPU并行执行

cd /home/weiyiran/code/SRframe
source /home/weiyiran/code/.conda/bin/activate /home/weiyiran/code/.conda

mkdir -p saved/baseline saved/alphafuse

echo "=============================================="
echo "SRframe 分批实验"
echo "使用GPU: 0, 1, 2"
echo "日志: 保存到各实验的saved目录中"
echo "=============================================="

# 实验运行函数
run_exp() {
    MODEL=$1; DATASET=$2; EMB=$3; GPU=$4; SAVE_DIR=$5
    
    if [ "$EMB" == "id" ]; then
        DATA_CFG="configs/data/${DATASET}_id.yaml"
    else
        DATA_CFG="configs/data/${DATASET}_review_item.yaml"
    fi
    
    echo "[GPU $GPU] $MODEL + $EMB on $DATASET"
    # 日志由run.py保存到对应的saved目录中
    python run.py \
        --config configs/model/${MODEL}.yaml ${DATA_CFG} configs/embedding/${EMB}.yaml \
        --gpu $GPU --save_dir saved/$SAVE_DIR
    echo "[完成] $MODEL + $EMB on $DATASET"
}

export -f run_exp

# ========== Baseline实验 (12个) ==========
echo ""
echo "========== 启动Baseline实验 =========="

# GPU 0: DiffuRec baseline
(
    run_exp diffurec baby id 0 baseline
    run_exp diffurec beauty id 0 baseline
    run_exp diffurec clothing id 0 baseline
    run_exp diffurec toys id 0 baseline
) &
PID0=$!

# GPU 1: DiQDiff baseline  
(
    run_exp diqdiff baby id 1 baseline
    run_exp diqdiff beauty id 1 baseline
    run_exp diqdiff clothing id 1 baseline
    run_exp diqdiff toys id 1 baseline
) &
PID1=$!

# GPU 2: DreamRec baseline
(
    run_exp dreamrec baby id 2 baseline
    run_exp dreamrec beauty id 2 baseline
    run_exp dreamrec clothing id 2 baseline
    run_exp dreamrec toys id 2 baseline
) &
PID2=$!

echo "等待Baseline实验完成..."
wait $PID0 $PID1 $PID2
echo "Baseline实验完成!"

# ========== AlphaFuse实验 ==========
EMBEDDINGS=(alphafuse llmesr llminit morec rlmrec unisrec whitenrec)

for emb in ${EMBEDDINGS[@]}; do
    echo ""
    echo "========== 启动 $emb 实验 =========="
    
    # GPU 0: DiffuRec
    (
        for ds in baby beauty clothing toys; do
            run_exp diffurec $ds $emb 0 alphafuse
        done
    ) &
    PID0=$!
    
    # GPU 1: DiQDiff
    (
        for ds in baby beauty clothing toys; do
            run_exp diqdiff $ds $emb 1 alphafuse
        done
    ) &
    PID1=$!
    
    # GPU 2: DreamRec
    (
        for ds in baby beauty clothing toys; do
            run_exp dreamrec $ds $emb 2 alphafuse
        done
    ) &
    PID2=$!
    
    wait $PID0 $PID1 $PID2
    echo "$emb 实验完成!"
done

echo ""
echo "=============================================="
echo "所有实验完成!"
echo "=============================================="
echo ""
echo "结果文件:"
find saved/ -name "results.yaml" -mmin -60 | head -20

