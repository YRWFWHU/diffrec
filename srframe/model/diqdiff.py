"""
DiQDiff模型实现
Distinguished Quantized Guidance for Diffusion-based Sequence Recommendation (WWW'25)
参考: https://github.com/WHUIR/DiQDiff

核心特性：
1. 意图聚类 (Intent Clustering) - 使用Gumbel-Softmax进行可微分聚类
2. 对比学习 (Contrastive Learning) - NCE损失增强表示学习
3. 融合去噪 - 结合历史表示、意图聚类和噪声进行去噪
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Dict, Tuple

from .base import SequentialRecommender
from .diffurec import (
    get_named_beta_schedule,
    _extract_into_tensor,
    create_named_schedule_sampler,
    SiLU,
    LayerNorm,
    TransformerEncoder
)
from ..embedding import create_embedding, ItemEmbedding


class DiQDiffDenoiser(nn.Module):
    """
    DiQDiff去噪器
    融合历史表示 + 意图聚类 + 噪声进行去噪
    与baseline完全一致
    """
    def __init__(
        self, 
        hidden_size: int, 
        max_len: int,
        num_blocks: int, 
        num_clusters: int,
        dropout: float,
        lambda_history: float,
        lambda_intent: float
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_clusters = num_clusters
        self.lambda_history = lambda_history
        self.lambda_intent = lambda_intent
        
        # 时间步嵌入
        time_embed_dim = hidden_size * 4
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_size, time_embed_dim),
            SiLU(),
            nn.Linear(time_embed_dim, hidden_size)
        )
        
        # Transformer
        self.att = TransformerEncoder(hidden_size, num_blocks, heads=4, dropout=dropout)
        
        # 意图聚类MLP
        self.cluster_mlp = nn.Sequential(
            nn.Linear(hidden_size * max_len, num_clusters)
        )
        
        # 输出层
        self.dropout = nn.Dropout(dropout)
        self.norm_diffu_rep = LayerNorm(hidden_size)
        
        # 存储聚类中心和标签
        self.centroids = None
        self.labels = None
    
    def timestep_embedding(self, timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        """生成正弦时间步嵌入"""
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=timesteps.device)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding
    
    def intent_cluster(self, item_embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        意图聚类
        使用Gumbel-Softmax进行可微分聚类分配
        
        Args:
            item_embeddings: [B, L, D] 物品序列embedding
        
        Returns:
            centers: [num_clusters, L, D] 聚类中心
            labels: [B] 聚类标签
        """
        B, L, D = item_embeddings.shape
        
        # 展平序列
        X = item_embeddings.view(B, -1)  # [B, L*D]
        
        # 预测聚类分配
        logits = self.cluster_mlp(X)  # [B, num_clusters]
        
        # Gumbel-Softmax进行可微分聚类
        soft_labels = F.gumbel_softmax(logits, tau=0.1, hard=True)  # [B, num_clusters]
        
        # 计算聚类中心
        centers = torch.zeros(self.num_clusters, L, D, device=item_embeddings.device)
        for i in range(self.num_clusters):
            mask = soft_labels[:, i].bool()
            if mask.sum() == 0:
                # 如果某个聚类没有样本，随机选择一个
                random_idx = torch.randint(0, B, (1,), device=item_embeddings.device)
                centers[i] = item_embeddings[random_idx].squeeze(0)
            else:
                centers[i] = item_embeddings[mask].mean(dim=0)
        
        # 获取硬标签
        labels = torch.argmax(soft_labels, dim=1)  # [B]
        
        return centers, labels
    
    def forward(
        self, 
        item_rep: torch.Tensor, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        mask_seq: torch.Tensor
    ) -> torch.Tensor:
        """
        去噪前向传播
        
        Args:
            item_rep: [B, L, D] 物品序列embedding
            x_t: [B, D] 当前噪声状态
            t: [B] 时间步（已缩放）
            mask_seq: [B, L] 序列掩码，1表示有效位置
        
        Returns:
            out: [B, D] 预测的x0
        """
        # 时间步嵌入
        emb_t = self.time_embed(self.timestep_embedding(t, self.hidden_size))
        x_t = x_t + emb_t
        
        # 计算意图聚类
        self.centroids, self.labels = self.intent_cluster(item_rep)
        
        # 获取每个样本对应的聚类中心
        batch_centroids = self.centroids[self.labels]  # [B, L, D]
        
        # 融合：历史表示 * lambda_history + 噪声 * 0.001 + 意图聚类 * lambda_intent
        # 与baseline完全一致的融合方式
        fused_input = (
            item_rep * self.lambda_history + 
            0.001 * x_t.unsqueeze(1) + 
            batch_centroids * self.lambda_intent
        )
        
        # Transformer处理
        res = self.att(fused_input, mask_seq)
        res = self.norm_diffu_rep(self.dropout(res))
        
        # 取最后一个位置
        out = res[:, -1, :]
        
        return out


class DiQDiffCore(nn.Module):
    """
    DiQDiff核心扩散模块
    """
    def __init__(
        self, 
        hidden_size: int,
        max_len: int,
        diffusion_steps: int, 
        noise_schedule: str,
        num_blocks: int,
        num_clusters: int,
        dropout: float,
        lambda_history: float,
        lambda_intent: float,
        schedule_sampler_name: str = "lossaware",
        rescale_timesteps: bool = True
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.diffusion_steps = diffusion_steps
        self.rescale_timesteps = rescale_timesteps
        
        # 获取beta schedule
        betas = get_named_beta_schedule(noise_schedule, diffusion_steps)
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        
        assert len(betas.shape) == 1
        assert (betas > 0).all() and (betas <= 1).all()
        
        # 计算扩散参数
        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        
        # q(x_t | x_0) 的计算参数
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        
        # q(x_{t-1} | x_t, x_0) 的参数
        self.posterior_mean_coef1 = betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        self.posterior_variance = betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        
        self.num_timesteps = int(self.betas.shape[0])
        
        # 时间步采样器
        self.schedule_sampler = create_named_schedule_sampler(schedule_sampler_name, self.num_timesteps)
        
        # 去噪器
        self.denoiser = DiQDiffDenoiser(
            hidden_size=hidden_size,
            max_len=max_len,
            num_blocks=num_blocks,
            num_clusters=num_clusters,
            dropout=dropout,
            lambda_history=lambda_history,
            lambda_intent=lambda_intent
        )
    
    def _scale_timesteps(self, t: torch.Tensor) -> torch.Tensor:
        """时间步缩放"""
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t.float()
    
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """前向扩散：q(x_t | x_0)"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_t = (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )
        return x_t
    
    def q_posterior_mean_variance(self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """计算后验均值"""
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        return posterior_mean
    
    def p_mean_variance(self, rep_item: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, mask_seq: torch.Tensor):
        """计算去噪分布的均值和方差"""
        x_0 = self.denoiser(rep_item, x_t, self._scale_timesteps(t), mask_seq)
        
        model_log_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        model_mean = self.q_posterior_mean_variance(x_start=x_0, x_t=x_t, t=t)
        
        return model_mean, model_log_variance
    
    def p_sample(self, item_rep: torch.Tensor, noise_x_t: torch.Tensor, t: torch.Tensor, mask_seq: torch.Tensor) -> torch.Tensor:
        """单步去噪采样"""
        model_mean, model_log_variance = self.p_mean_variance(item_rep, noise_x_t, t, mask_seq)
        noise = torch.randn_like(noise_x_t)
        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(noise_x_t.shape) - 1))))
        sample_xt = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
        return sample_xt
    
    def reverse_p_sample(self, item_rep: torch.Tensor, noise_x_t: torch.Tensor, mask_seq: torch.Tensor) -> torch.Tensor:
        """完整反向采样"""
        device = item_rep.device
        indices = list(range(self.num_timesteps))[::-1]
        
        for i in indices:
            t = torch.tensor([i] * item_rep.shape[0], device=device)
            with torch.no_grad():
                noise_x_t = self.p_sample(item_rep, noise_x_t, t, mask_seq)
        
        return noise_x_t
    
    def forward(self, item_rep: torch.Tensor, item_tag: torch.Tensor, mask_seq: torch.Tensor):
        """训练前向传播"""
        noise = torch.randn_like(item_tag)
        t, weights = self.schedule_sampler.sample(item_rep.shape[0], item_tag.device)
        
        x_t = self.q_sample(item_tag, t, noise=noise)
        x_0 = self.denoiser(item_rep, x_t, self._scale_timesteps(t), mask_seq)
        
        return x_0, self.denoiser.centroids, weights, t


class DiQDiff(SequentialRecommender):
    """
    DiQDiff: Distinguished Quantized Guidance for Diffusion-based Sequence Recommendation
    
    核心特性：
    - 意图聚类：使用Gumbel-Softmax进行可微分聚类
    - 对比学习：NCE损失增强表示学习
    - 融合去噪：结合历史表示、意图聚类和噪声
    - 支持可插拔的embedding模块（如AlphaFuse等）
    """
    
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        
        # 模型参数
        self.embedding_size = config.get("embedding_size", 128)  # 扩散模型数据维度
        self.max_len = self.max_seq_length  # 使用基类的max_seq_length
        self.num_blocks = config.get("num_layers", config.get("num_blocks", 4))
        self.diffusion_steps = config.get("diffusion_steps", 32)
        self.noise_schedule = config.get("noise_schedule", "trunc_lin")
        self.schedule_sampler_name = config.get("schedule_sampler", "lossaware")
        self.rescale_timesteps = config.get("rescale_timesteps", True)
        self.dropout = config.get("dropout", 0.1)
        self.emb_dropout = config.get("emb_dropout", 0.3)
        
        # DiQDiff特有参数
        self.num_clusters = config.get("num_cluster", 32)
        self.lambda_intent = config.get("lambda_intent", 0.4)
        self.lambda_history = config.get("lambda_history", 0.6)
        self.lambda_contra = config.get("lambda_contra", 1.0)
        
        # 可插拔的物品嵌入模块
        self.embedding_type = config.get("embedding_type", "id")
        self._init_item_embedding(config, dataset)
        
        # 获取embedding模块的实际输出维度
        actual_emb_dim = getattr(self.item_embedding, 'embedding_dim', self.embedding_size)
        
        # Embedding层 - 使用实际的embedding输出维度
        self.embed_dropout = nn.Dropout(self.emb_dropout)
        self.LayerNorm = LayerNorm(actual_emb_dim)
        
        # 扩散模块 - 使用实际的embedding输出维度
        self.diffu = DiQDiffCore(
            hidden_size=actual_emb_dim,
            max_len=self.max_len,
            diffusion_steps=self.diffusion_steps,
            noise_schedule=self.noise_schedule,
            num_blocks=self.num_blocks,
            num_clusters=self.num_clusters,
            dropout=self.dropout,
            lambda_history=self.lambda_history,
            lambda_intent=self.lambda_intent,
            schedule_sampler_name=self.schedule_sampler_name,
            rescale_timesteps=self.rescale_timesteps
        )
        
        # 损失函数
        self.loss_ce = nn.CrossEntropyLoss()
        
        # 移动到设备
        self.to(self.device)
    
    def _init_item_embedding(self, config, dataset):
        """
        初始化物品embedding模块
        支持多种embedding类型：id, alphafuse, morec, whitenrec等
        """
        embedding_type = self.embedding_type
        
        if embedding_type == "id":
            # 标准ID embedding
            self.item_embedding = ItemEmbedding(
                num_items=self.n_items,
                embedding_dim=self.embedding_size,
                padding_idx=0,
                init_type="normal"
            )
        else:
            # 使用语义增强embedding
            semantic_weight = dataset.get_preload_weight("item_emb")
            if semantic_weight is None:
                raise ValueError(f"Embedding type '{embedding_type}' requires preloaded 'item_emb'. "
                                "Please check your config and data files.")
            
            # 从config提取embedding相关参数
            emb_kwargs = {
                "num_items": self.n_items,
                "semantic_weight": semantic_weight,
                "output_dim": self.embedding_size,
                # AlphaFuse特有参数
                "null_dim": config.get("null_dim", 64),
                "scale": config.get("semantic_scale", 40.0),
                "standardization": config.get("standardization", True),
                "cover": config.get("cover", False),
                "init_type": config.get("id_init_type", "zeros"),
            }
            
            self.item_embedding = create_embedding(
                embedding_type=embedding_type,
                **emb_kwargs
            )
    
    def contra_loss(self, diffu_rep: torch.Tensor) -> torch.Tensor:
        """
        对比学习损失（NCE Loss）
        与baseline完全一致
        
        Args:
            diffu_rep: [B, D] 扩散后的表示
        
        Returns:
            loss: 对比损失
        """
        temperature = 0.07
        
        # 计算余弦相似度
        similarities = F.cosine_similarity(
            diffu_rep.unsqueeze(1), 
            diffu_rep.unsqueeze(0), 
            dim=2
        ) / temperature  # [B, B]
        
        # 正样本（对角线）
        positives = torch.diag(similarities)  # [B]
        
        # 负样本（非对角线）
        mask = ~torch.eye(len(diffu_rep), dtype=torch.bool, device=diffu_rep.device)
        negatives = similarities[mask].view(len(diffu_rep), -1)  # [B, B-1]
        
        # NCE Loss
        logits = torch.cat([positives.unsqueeze(1), negatives], dim=1)  # [B, B]
        labels = torch.zeros(len(diffu_rep), dtype=torch.long, device=diffu_rep.device)
        
        loss = F.cross_entropy(logits, labels)
        return loss
    
    def forward(self, interaction: Dict[str, torch.Tensor], train_flag: bool = True):
        """
        前向传播
        
        Returns:
            rep_diffu: 扩散后的表示
            centroids: 聚类中心
        """
        item_seq = interaction[self.ITEM_SEQ]  # [B, L]
        target_item = interaction[self.POS_ITEM_ID]  # [B]
        
        # 获取物品embedding（支持可插拔embedding模块）
        item_embeddings = self.item_embedding(item_seq)  # [B, L, D]
        item_embeddings = self.embed_dropout(item_embeddings)
        item_embeddings = self.LayerNorm(item_embeddings)
        
        # 计算掩码
        mask_seq = (item_seq > 0).float()
        
        if train_flag:
            tag_emb = self.item_embedding(target_item)  # [B, D]
            rep_diffu, centroids, weights, t = self.diffu(item_embeddings, tag_emb, mask_seq)
            return rep_diffu, centroids, weights, t
        else:
            noise_x_t = torch.randn_like(item_embeddings[:, -1, :])
            rep_diffu = self.diffu.reverse_p_sample(item_embeddings, noise_x_t, mask_seq)
            return rep_diffu, None, None, None
    
    def diffu_rep_pre(self, rep_diffu: torch.Tensor) -> torch.Tensor:
        """计算预测分数"""
        all_item_emb = self.item_embedding.get_all_embeddings()  # [n_items, D]
        scores = torch.matmul(rep_diffu, all_item_emb.t())
        return scores
    
    def calculate_loss(self, interaction: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算训练损失
        
        Returns:
            loss: CE损失 + lambda_contra * 对比损失
            loss_info: 各个loss的详细信息
        """
        target_item = interaction[self.POS_ITEM_ID]  # [B]
        
        rep_diffu, centroids, weights, t = self.forward(interaction, train_flag=True)
        scores = self.diffu_rep_pre(rep_diffu)
        
        # 交叉熵损失
        ce_loss = self.loss_ce(scores, target_item)
        
        # 对比损失
        contra_loss = self.contra_loss(rep_diffu)
        
        # 总损失
        loss = ce_loss + self.lambda_contra * contra_loss
        
        # 更新损失感知采样器
        if hasattr(self.diffu.schedule_sampler, 'update_with_all_losses'):
            with torch.no_grad():
                per_sample_loss = F.cross_entropy(scores, target_item, reduction='none')
                self.diffu.schedule_sampler.update_with_all_losses(t, per_sample_loss)
        
        # 构建loss信息
        loss_info = {
            "ce": ce_loss.item(),
            "contra": contra_loss.item(),
        }
        
        return loss, loss_info
    
    def predict(self, interaction: Dict[str, torch.Tensor]) -> torch.Tensor:
        """预测单个目标物品的分数"""
        target_item = interaction[self.POS_ITEM_ID]
        
        rep_diffu, _, _, _ = self.forward(interaction, train_flag=False)
        scores = self.diffu_rep_pre(rep_diffu)
        
        batch_size = target_item.shape[0]
        score = scores[torch.arange(batch_size, device=scores.device), target_item]
        
        return score
    
    def full_sort_predict(self, interaction: Dict[str, torch.Tensor]) -> torch.Tensor:
        """预测所有物品的分数"""
        rep_diffu, _, _, _ = self.forward(interaction, train_flag=False)
        scores = self.diffu_rep_pre(rep_diffu)
        
        return scores

