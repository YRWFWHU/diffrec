"""
训练器模块
实现训练循环、早停、模型保存等功能
支持多种loss展示
"""
import os
import time
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, Tuple, Union
from pathlib import Path
from collections import defaultdict

from .evaluator import Evaluator


class Trainer:
    """
    模型训练器
    
    功能:
    - 训练循环
    - 验证评估
    - 早停机制
    - 学习率调度
    - 多种loss展示
    - 模型保存/加载
    """
    
    def __init__(self, config, model, logger=None):
        self.config = config
        self.device = config["device"]
        
        # Logger (如果没有传入，使用默认的SRframe logger)
        self.logger = logger or logging.getLogger("SRframe")
        
        # 将模型移动到设备
        self.model = model.to(self.device)
        
        # 训练参数
        self.epochs = config["epochs"]
        self.learning_rate = config["learning_rate"]
        self.weight_decay = config.get("weight_decay", 0.0)
        self.learner = config.get("learner", "adam")
        self.clip_grad_norm = config.get("clip_grad_norm", None)
        
        # 学习率调度参数
        self.lr_decay_step = config.get("lr_decay_step", 100)
        self.lr_gamma = config.get("lr_gamma", 0.1)
        
        # 评估参数
        self.eval_step = config.get("eval_step", 1)
        self.stopping_step = config.get("stopping_step", 10)
        self.valid_metric = config.get("valid_metric", "NDCG@10")
        self.valid_metric_bigger = True
        
        # 保存路径
        self.checkpoint_dir = Path(config.get("checkpoint_dir", "./saved"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 优化器
        self.optimizer = self._build_optimizer()
        
        # 学习率调度器
        self.lr_scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=self.lr_decay_step, 
            gamma=self.lr_gamma
        )
        
        # 评估器
        self.evaluator = Evaluator(config)
        
        # 训练状态
        self.best_valid_score = -float('inf')
        self.best_valid_result = None
        self.cur_step = 0
        self.best_epoch = 0
        
        # 记录所有验证结果
        self.valid_history = []  # 存储所有validation结果
        self.train_history = []  # 存储所有训练loss
    
    def _build_optimizer(self) -> optim.Optimizer:
        """构建优化器"""
        params = self.model.parameters()
        
        if self.learner.lower() == "adam":
            optimizer = optim.Adam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == "adamw":
            optimizer = optim.AdamW(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == "sgd":
            optimizer = optim.SGD(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        else:
            optimizer = optim.Adam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        
        return optimizer
    
    def _format_loss_info(self, loss_info: Dict[str, float]) -> str:
        """格式化loss信息用于显示"""
        if not loss_info:
            return ""
        
        # 计算总loss（用于计算占比）
        total = sum(abs(v) for v in loss_info.values())
        
        parts = []
        for name, value in loss_info.items():
            if total > 0:
                ratio = abs(value) / total * 100
                parts.append(f"{name}: {value:.4f} ({ratio:.1f}%)")
            else:
                parts.append(f"{name}: {value:.4f}")
        
        return " | ".join(parts)
    
    def _train_epoch(self, train_loader, epoch: int) -> Tuple[float, Dict[str, float]]:
        """
        训练一个epoch
        
        Returns:
            total_loss: 平均总损失
            avg_loss_info: 各个loss的平均值
        """
        self.model.train()
        total_loss = 0.0
        loss_info_accum = defaultdict(float)
        num_batches = len(train_loader)
        
        for batch_idx, batch in enumerate(train_loader):
            # 移动到设备
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # 前向传播
            self.optimizer.zero_grad()
            result = self.model.calculate_loss(batch)
            
            # 处理返回值：支持返回(loss, loss_info)或仅返回loss
            if isinstance(result, tuple):
                loss, loss_info = result
            else:
                loss = result
                loss_info = {"loss": loss.item()}
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            if self.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
            
            self.optimizer.step()
            
            # 累积loss
            total_loss += loss.item()
            for name, value in loss_info.items():
                if isinstance(value, torch.Tensor):
                    value = value.item()
                loss_info_accum[name] += value
        
        # 计算平均值
        avg_loss = total_loss / num_batches
        avg_loss_info = {k: v / num_batches for k, v in loss_info_accum.items()}
        
        return avg_loss, avg_loss_info
    
    def _valid_epoch(self, valid_loader) -> Dict[str, float]:
        """验证一个epoch"""
        return self.evaluator.evaluate_batches(self.model, valid_loader, self.device)
    
    def save_checkpoint(self, epoch: int, filename: str = None):
        """保存模型检查点"""
        if filename is None:
            filename = f"model_epoch_{epoch}.pth"
        
        filepath = self.checkpoint_dir / filename
        
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_valid_score": self.best_valid_score,
            "config": self.config._config if hasattr(self.config, '_config') else dict(self.config),
        }
        
        torch.save(state, filepath)
    
    def load_checkpoint(self, filepath: str):
        """加载模型检查点"""
        state = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.best_valid_score = state.get("best_valid_score", -float('inf'))
        
        return state.get("epoch", 0)
    
    def fit(
        self, 
        train_loader, 
        valid_loader, 
        saved: bool = True,
        show_progress: bool = True
    ) -> Tuple[float, Dict[str, float]]:
        """
        训练模型
        
        Args:
            train_loader: 训练数据加载器
            valid_loader: 验证数据加载器
            saved: 是否保存最佳模型
            show_progress: 是否显示进度
            
        Returns:
            (最佳验证分数, 最佳验证结果)
        """
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"开始训练 | Epochs: {self.epochs} | LR: {self.learning_rate}")
        self.logger.info(f"{'='*60}\n")
        
        for epoch in range(1, self.epochs + 1):
            start_time = time.time()
            
            # 训练
            train_loss, loss_info = self._train_epoch(train_loader, epoch)
            
            # 学习率调度
            self.lr_scheduler.step()
            current_lr = self.lr_scheduler.get_last_lr()[0]
            
            # 打印epoch总结
            elapsed = time.time() - start_time
            loss_str = self._format_loss_info(loss_info)
            self.logger.info(f"Epoch {epoch:3d} | Loss: {train_loss:.4f} | {loss_str} | LR: {current_lr:.2e} | Time: {elapsed:.1f}s")
            
            # 记录训练历史
            train_record = {
                "epoch": epoch,
                "loss": train_loss,
                "lr": current_lr,
                "time": elapsed
            }
            train_record.update(loss_info)  # 添加各个loss分量
            self.train_history.append(train_record)
            
            # 验证
            if epoch != 0 and epoch % self.eval_step == 0:
                self.logger.info(f"\n  📊 Evaluating...")
                
                valid_result = self._valid_epoch(valid_loader)
                valid_score = valid_result.get(self.valid_metric, 0.0)
                
                # 是否更新
                flag_update = False
                if valid_score > self.best_valid_score:
                    flag_update = True
                    self.best_valid_score = valid_score
                    self.best_valid_result = valid_result
                    self.best_epoch = epoch
                    self.cur_step = 0
                    
                    if saved:
                        self.save_checkpoint(epoch, "best_model.pth")
                else:
                    self.cur_step += 1
                
                # 记录验证历史
                valid_record = {"epoch": epoch}
                valid_record.update(valid_result)
                self.valid_history.append(valid_record)
                
                # 打印验证结果
                result_str = self.evaluator.format_results(valid_result)
                status = "🌟 New Best!" if flag_update else f"⏳ Patience: {self.cur_step}/{self.stopping_step}"
                self.logger.info(f"  └─ Valid: {result_str}")
                self.logger.info(f"  └─ Best {self.valid_metric}: {self.best_valid_score:.4f} @ Epoch {self.best_epoch} | {status}")
                self.logger.info("")
                
                # 早停检查
                if self.cur_step >= self.stopping_step:
                    self.logger.info(f"⚠️  早停触发 (patience={self.stopping_step})")
                    break
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"✅ 训练完成!")
        self.logger.info(f"   最佳Epoch: {self.best_epoch}")
        self.logger.info(f"   最佳{self.valid_metric}: {self.best_valid_score:.4f}")
        self.logger.info(f"{'='*60}\n")
        
        return self.best_valid_score, self.best_valid_result
    
    def evaluate(
        self, 
        test_loader, 
        load_best_model: bool = True,
        show_progress: bool = True
    ) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            test_loader: 测试数据加载器
            load_best_model: 是否加载最佳模型
            show_progress: 是否显示进度
            
        Returns:
            测试结果字典
        """
        if load_best_model:
            best_model_path = self.checkpoint_dir / "best_model.pth"
            if best_model_path.exists():
                self.load_checkpoint(str(best_model_path))
                self.logger.info(f"📂 已加载最佳模型: {best_model_path}")
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"🧪 测试评估")
        self.logger.info(f"{'='*60}")
        
        test_result = self.evaluator.evaluate_batches(self.model, test_loader, self.device)
        
        self.logger.info(f"\n{self.evaluator.format_results(test_result)}")
        
        return test_result
