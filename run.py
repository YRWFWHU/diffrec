#!/usr/bin/env python
"""
SRframe 运行脚本
轻量级序列推荐框架
"""
import os
import sys
import argparse

# 在导入torch之前解析GPU参数并设置环境变量
# 这是必须的，因为CUDA_VISIBLE_DEVICES必须在torch初始化前设置
def _parse_gpu_arg():
    """快速解析--gpu参数"""
    for i, arg in enumerate(sys.argv):
        if arg == "--gpu" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None

_gpu = _parse_gpu_arg()
if _gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu

import random
import logging
import yaml
from datetime import datetime
import numpy as np
import torch

from srframe.config import Config
from srframe.data import SequentialDataset, create_dataloaders
from srframe.model import DiffuRec, DiQDiff, DreamRec
from srframe.trainer import Trainer


def setup_logger(save_dir: str, log_file: str = "train.log"):
    """设置logger，同时输出到控制台和文件"""
    logger = logging.getLogger("SRframe")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    # 控制台handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # 文件handler
    file_handler = logging.FileHandler(os.path.join(save_dir, log_file), mode='w')
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)
    
    return logger


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description="SRframe - 轻量级序列推荐框架")
    parser.add_argument(
        "--config", 
        type=str, 
        nargs="+",
        default=["configs/diffurec.yaml"],
        help="配置文件路径（可以指定多个，后面的会覆盖前面的）"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["DiffuRec", "DiQDiff", "DreamRec"],
        help="模型名称 (默认从配置文件读取)"
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="指定GPU设备ID，如 '0' 或 '0,1' (默认使用配置文件中的设置)"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="saved",
        help="模型和日志保存目录 (默认: saved)"
    )
    args = parser.parse_args()
    
    # 设置GPU
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    
    # 加载配置（支持多配置文件）
    config = Config(config_file_list=args.config)
    
    # 如果指定了GPU，更新config中的device
    if args.gpu is not None:
        config._config["device"] = "cuda:0"
    
    # 获取模型名称
    model_name = args.model or config.get("model", "DiffuRec")
    dataset_name = config.get("dataset", "unknown")
    
    # 创建保存目录: saved/ModelName_Dataset_时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{model_name}_{dataset_name}_{timestamp}"
    save_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # 设置logger
    logger = setup_logger(save_dir)
    
    logger.info(f"{'='*60}")
    logger.info(f"SRframe 实验运行")
    logger.info(f"{'='*60}")
    logger.info(f"保存目录: {save_dir}")
    if args.gpu is not None:
        logger.info(f"使用GPU: {args.gpu}")
    
    # 设置随机种子
    set_seed(config["seed"])
    
    # 保存配置到文件
    config_save_path = os.path.join(save_dir, "config.yaml")
    with open(config_save_path, 'w') as f:
        yaml.dump(dict(config._config), f, default_flow_style=False, allow_unicode=True)
    logger.info(f"配置已保存到: {config_save_path}")
    
    # 打印配置
    logger.info(f"\n{config}")
    
    # 加载数据集
    logger.info(f"\n{'='*50}")
    logger.info("加载数据集")
    logger.info(f"{'='*50}")
    dataset = SequentialDataset(config)
    
    # 创建数据加载器
    logger.info(f"\n{'='*50}")
    logger.info("创建数据加载器")
    logger.info(f"{'='*50}")
    train_loader, valid_loader, test_loader = create_dataloaders(dataset, config)
    
    # 创建模型
    logger.info(f"\n{'='*50}")
    logger.info(f"创建模型: {model_name}")
    logger.info(f"{'='*50}")
    
    MODEL_REGISTRY = {
        "DiffuRec": DiffuRec,
        "DiQDiff": DiQDiff,
        "DreamRec": DreamRec,
    }
    
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型: {model_name}，可选: {list(MODEL_REGISTRY.keys())}")
    
    model = MODEL_REGISTRY[model_name](config, dataset)
    
    # 打印模型信息
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数量: {n_params:,}")
    logger.info(f"设备: {config['device']}")
    
    # 创建训练器（设置checkpoint目录为实验独立目录）
    config._config["checkpoint_dir"] = save_dir
    trainer = Trainer(config, model, logger=logger)
    
    # 训练
    best_valid_score, best_valid_result = trainer.fit(train_loader, valid_loader)
    
    # 测试
    test_result = trainer.evaluate(test_loader)
    
    # 打印最终结果
    logger.info(f"\n{'='*60}")
    logger.info("最终结果")
    logger.info(f"{'='*60}")
    logger.info(f"验证集 {config['valid_metric']}: {best_valid_score:.4f}")
    logger.info("验证集结果:")
    logger.info(trainer.evaluator.format_results(best_valid_result))
    logger.info("测试集结果:")
    logger.info(trainer.evaluator.format_results(test_result))
    
    # 保存最佳模型
    model_save_path = os.path.join(save_dir, "best_model.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': dict(config._config),
        'best_valid_score': best_valid_score,
        'best_valid_result': best_valid_result,
        'test_result': test_result,
    }, model_save_path)
    logger.info(f"\n最佳模型已保存到: {model_save_path}")
    
    # 保存结果到文件
    result_save_path = os.path.join(save_dir, "results.yaml")
    results = {
        'best_epoch': trainer.best_epoch,
        'best_valid_score': float(best_valid_score),
        'valid_result': {k: float(v) for k, v in best_valid_result.items()},
        'test_result': {k: float(v) for k, v in test_result.items()},
    }
    with open(result_save_path, 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    logger.info(f"结果已保存到: {result_save_path}")
    
    # 保存完整训练历史到CSV（方便分析）
    import pandas as pd
    
    # 保存训练loss历史
    if trainer.train_history:
        train_df = pd.DataFrame(trainer.train_history)
        train_csv_path = os.path.join(save_dir, "train_history.csv")
        train_df.to_csv(train_csv_path, index=False)
        logger.info(f"训练历史已保存到: {train_csv_path}")
    
    # 保存验证结果历史
    if trainer.valid_history:
        valid_df = pd.DataFrame(trainer.valid_history)
        valid_csv_path = os.path.join(save_dir, "valid_history.csv")
        valid_df.to_csv(valid_csv_path, index=False)
        logger.info(f"验证历史已保存到: {valid_csv_path}")
    
    logger.info(f"\n{'='*60}")
    logger.info(f"实验完成! 所有文件保存在: {save_dir}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
