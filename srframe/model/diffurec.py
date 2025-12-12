"""
DiffuRec模型实现
与baseline完全一致的实现
参考: https://github.com/WHUIR/DiffuRec
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Dict, Optional, Tuple
from abc import ABC, abstractmethod

from .base import SequentialRecommender


# ===================== Beta Schedule =====================

def get_named_beta_schedule(schedule_name: str, num_diffusion_timesteps: int) -> np.ndarray:
    """
    获取预定义的beta schedule
    与baseline完全一致
    """
    if schedule_name == "linear":
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps, 
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        )
    elif schedule_name == 'sqrt':
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: 1 - np.sqrt(t + 0.0001)
        )
    elif schedule_name == "trunc_cos":
        return betas_for_alpha_bar_left(
            num_diffusion_timesteps, 
            lambda t: np.cos((t + 0.1) / 1.1 * np.pi / 2) ** 2
        )
    elif schedule_name == 'trunc_lin':
        # baseline默认使用的schedule
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001 + 0.01
        beta_end = scale * 0.02 + 0.01
        if beta_end > 1:
            beta_end = scale * 0.001 + 0.01
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == 'pw_lin':
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001 + 0.01
        beta_mid = scale * 0.0001
        beta_end = scale * 0.02
        first_part = np.linspace(beta_start, beta_mid, 10, dtype=np.float64)
        second_part = np.linspace(beta_mid, beta_end, num_diffusion_timesteps - 10, dtype=np.float64)
        return np.concatenate([first_part, second_part])
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps: int, alpha_bar, max_beta: float = 0.999) -> np.ndarray:
    """从alpha_bar函数创建beta schedule"""
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


def betas_for_alpha_bar_left(num_diffusion_timesteps: int, alpha_bar, max_beta: float = 0.999) -> np.ndarray:
    """从alpha_bar函数创建beta schedule（左移版本）"""
    betas = []
    betas.append(min(1 - alpha_bar(0), max_beta))
    for i in range(num_diffusion_timesteps - 1):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


def _extract_into_tensor(arr: np.ndarray, timesteps: torch.Tensor, broadcast_shape) -> torch.Tensor:
    """从1-D numpy数组中提取值"""
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


# ===================== Schedule Sampler =====================

class ScheduleSampler(ABC):
    """时间步采样器基类"""
    
    @abstractmethod
    def weights(self) -> np.ndarray:
        """获取每个扩散步的权重"""
        pass
    
    def sample(self, batch_size: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """重要性采样时间步"""
        w = self.weights()
        p = w / np.sum(w)
        indices_np = np.random.choice(len(p), size=(batch_size,), p=p)
        indices = torch.from_numpy(indices_np).long().to(device)
        weights_np = 1 / (len(p) * p[indices_np])
        weights = torch.from_numpy(weights_np).float().to(device)
        return indices, weights


class UniformSampler(ScheduleSampler):
    """均匀采样器"""
    def __init__(self, num_timesteps: int):
        self.num_timesteps = num_timesteps
        self._weights = np.ones([self.num_timesteps])
    
    def weights(self) -> np.ndarray:
        return self._weights


class LossSecondMomentResampler(ScheduleSampler):
    """
    损失感知采样器
    根据每个时间步的历史损失动态调整采样概率
    与baseline完全一致
    """
    def __init__(self, num_timesteps: int, history_per_term: int = 10, uniform_prob: float = 0.001):
        self.num_timesteps = num_timesteps
        self.history_per_term = history_per_term
        self.uniform_prob = uniform_prob
        self._loss_history = np.zeros([self.num_timesteps, history_per_term], dtype=np.float64)
        self._loss_counts = np.zeros([self.num_timesteps], dtype=np.int64)
    
    def weights(self) -> np.ndarray:
        if not self._warmed_up():
            return np.ones([self.num_timesteps], dtype=np.float64)
        weights = np.sqrt(np.mean(self._loss_history ** 2, axis=-1))
        weights /= np.sum(weights)
        weights *= 1 - self.uniform_prob
        weights += self.uniform_prob / len(weights)
        return weights
    
    def update_with_all_losses(self, ts: torch.Tensor, losses: torch.Tensor):
        """使用损失更新权重"""
        ts_list = ts.cpu().numpy().tolist()
        losses_list = losses.cpu().numpy().tolist()
        for t, loss in zip(ts_list, losses_list):
            if self._loss_counts[t] == self.history_per_term:
                self._loss_history[t, :-1] = self._loss_history[t, 1:]
                self._loss_history[t, -1] = loss
            else:
                self._loss_history[t, self._loss_counts[t]] = loss
                self._loss_counts[t] += 1
    
    def _warmed_up(self) -> bool:
        return (self._loss_counts == self.history_per_term).all()


def create_named_schedule_sampler(name: str, num_timesteps: int) -> ScheduleSampler:
    """创建时间步采样器"""
    if name == "uniform":
        return UniformSampler(num_timesteps)
    elif name == "lossaware":
        return LossSecondMomentResampler(num_timesteps)
    else:
        raise NotImplementedError(f"unknown schedule sampler: {name}")


# ===================== Network Modules =====================

class SiLU(nn.Module):
    """SiLU激活函数"""
    def forward(self, x):
        return x * torch.sigmoid(x)


class LayerNorm(nn.Module):
    """TensorFlow风格的LayerNorm"""
    def __init__(self, hidden_size: int, eps: float = 1e-12):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
    
    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class SublayerConnection(nn.Module):
    """残差连接 + LayerNorm"""
    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        self.norm = LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class PositionwiseFeedForward(nn.Module):
    """前馈网络（GELU激活）"""
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(hidden_size, hidden_size * 4)
        self.w_2 = nn.Linear(hidden_size * 4, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_normal_(self.w_1.weight)
        nn.init.xavier_normal_(self.w_2.weight)
    
    def forward(self, hidden):
        hidden = self.w_1(hidden)
        # GELU激活
        activation = 0.5 * hidden * (1 + torch.tanh(
            math.sqrt(2 / math.pi) * (hidden + 0.044715 * torch.pow(hidden, 3))
        ))
        return self.w_2(self.dropout(activation))


class MultiHeadedAttention(nn.Module):
    """多头注意力"""
    def __init__(self, heads: int, hidden_size: int, dropout: float):
        super().__init__()
        assert hidden_size % heads == 0
        self.size_head = hidden_size // heads
        self.num_heads = heads
        self.linear_layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(3)])
        self.w_layer = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(p=dropout)
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_normal_(self.w_layer.weight)
    
    def forward(self, q, k, v, mask=None):
        batch_size = q.shape[0]
        q, k, v = [
            l(x).view(batch_size, -1, self.num_heads, self.size_head).transpose(1, 2) 
            for l, x in zip(self.linear_layers, (q, k, v))
        ]
        corr = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        
        if mask is not None:
            mask = mask.unsqueeze(1).repeat([1, corr.shape[1], 1]).unsqueeze(-1).repeat([1, 1, 1, corr.shape[-1]])
            corr = corr.masked_fill(mask == 0, -1e9)
        
        prob_attn = F.softmax(corr, dim=-1)
        if self.dropout is not None:
            prob_attn = self.dropout(prob_attn)
        
        hidden = torch.matmul(prob_attn, v)
        hidden = self.w_layer(hidden.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.size_head))
        return hidden


class TransformerBlock(nn.Module):
    """Transformer块"""
    def __init__(self, hidden_size: int, attn_heads: int, dropout: float):
        super().__init__()
        self.attention = MultiHeadedAttention(heads=attn_heads, hidden_size=hidden_size, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size=hidden_size, dropout=dropout)
        self.input_sublayer = SublayerConnection(hidden_size=hidden_size, dropout=dropout)
        self.output_sublayer = SublayerConnection(hidden_size=hidden_size, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, hidden, mask):
        hidden = self.input_sublayer(hidden, lambda _hidden: self.attention.forward(_hidden, _hidden, _hidden, mask=mask))
        hidden = self.output_sublayer(hidden, self.feed_forward)
        return self.dropout(hidden)


class TransformerEncoder(nn.Module):
    """Transformer编码器"""
    def __init__(self, hidden_size: int, num_blocks: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(hidden_size, heads, dropout) for _ in range(num_blocks)
        ])
    
    def forward(self, hidden, mask):
        for transformer in self.transformer_blocks:
            hidden = transformer.forward(hidden, mask)
        return hidden


# ===================== DiffuRec Core =====================

class Diffu_xstart(nn.Module):
    """
    去噪器模块
    预测x0（原始目标embedding）
    与baseline完全一致
    """
    def __init__(self, hidden_size: int, num_blocks: int, dropout: float, lambda_uncertainty: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.lambda_uncertainty = lambda_uncertainty
        
        # 时间步嵌入
        time_embed_dim = hidden_size * 4
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_size, time_embed_dim),
            SiLU(),
            nn.Linear(time_embed_dim, hidden_size)
        )
        
        # Transformer
        self.att = TransformerEncoder(hidden_size, num_blocks, heads=4, dropout=dropout)
        
        # 输出层
        self.dropout = nn.Dropout(dropout)
        self.norm_diffu_rep = LayerNorm(hidden_size)
    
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
    
    def forward(self, rep_item: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, mask_seq: torch.Tensor):
        """
        Args:
            rep_item: [B, L, D] 物品序列embedding
            x_t: [B, D] 当前噪声状态
            t: [B] 时间步（已缩放）
            mask_seq: [B, L] 序列掩码，1表示有效位置
        
        Returns:
            out: [B, D] 预测的x0
            rep_diffu: [B, L, D] 去噪后的序列表示
        """
        # 时间步嵌入
        emb_t = self.time_embed(self.timestep_embedding(t, self.hidden_size))
        x_t = x_t + emb_t
        
        # 采样不确定性系数（与baseline一致）
        lambda_uncertainty = torch.normal(
            mean=torch.full(rep_item.shape, self.lambda_uncertainty),
            std=torch.full(rep_item.shape, self.lambda_uncertainty)
        ).to(x_t.device)
        
        # 注意力
        rep_diffu = self.att(rep_item + lambda_uncertainty * x_t.unsqueeze(1), mask_seq)
        rep_diffu = self.norm_diffu_rep(self.dropout(rep_diffu))
        out = rep_diffu[:, -1, :]
        
        return out, rep_diffu


class DiffuRecCore(nn.Module):
    """
    DiffuRec核心扩散模块
    与baseline完全一致
    """
    def __init__(
        self, 
        hidden_size: int, 
        diffusion_steps: int, 
        noise_schedule: str,
        num_blocks: int,
        dropout: float,
        lambda_uncertainty: float,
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
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)
        
        # q(x_{t-1} | x_t, x_0) 的参数
        self.posterior_mean_coef1 = betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        self.posterior_variance = betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        
        self.num_timesteps = int(self.betas.shape[0])
        
        # 时间步采样器
        self.schedule_sampler = create_named_schedule_sampler(schedule_sampler_name, self.num_timesteps)
        
        # 去噪器
        self.xstart_model = Diffu_xstart(hidden_size, num_blocks, dropout, lambda_uncertainty)
    
    def _scale_timesteps(self, t: torch.Tensor) -> torch.Tensor:
        """时间步缩放"""
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t.float()
    
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """
        前向扩散：q(x_t | x_0)
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        assert noise.shape == x_start.shape
        x_t = (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )
        return x_t
    
    def q_posterior_mean_variance(self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        计算后验均值：q(x_{t-1} | x_t, x_0)
        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        return posterior_mean
    
    def p_mean_variance(self, rep_item: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, mask_seq: torch.Tensor):
        """
        计算去噪分布的均值和方差
        """
        model_output, _ = self.xstart_model(rep_item, x_t, self._scale_timesteps(t), mask_seq)
        x_0 = model_output  # 预测x0
        
        model_log_variance = np.log(np.append(self.posterior_variance[1], self.betas[1:]))
        model_log_variance = _extract_into_tensor(model_log_variance, t, x_t.shape)
        
        model_mean = self.q_posterior_mean_variance(x_start=x_0, x_t=x_t, t=t)
        return model_mean, model_log_variance
    
    def p_sample(self, item_rep: torch.Tensor, noise_x_t: torch.Tensor, t: torch.Tensor, mask_seq: torch.Tensor) -> torch.Tensor:
        """
        单步去噪采样
        """
        model_mean, model_log_variance = self.p_mean_variance(item_rep, noise_x_t, t, mask_seq)
        noise = torch.randn_like(noise_x_t)
        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(noise_x_t.shape) - 1))))
        sample_xt = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
        return sample_xt
    
    def reverse_p_sample(self, item_rep: torch.Tensor, noise_x_t: torch.Tensor, mask_seq: torch.Tensor) -> torch.Tensor:
        """
        完整反向采样：从噪声生成目标embedding
        """
        device = next(self.xstart_model.parameters()).device
        indices = list(range(self.num_timesteps))[::-1]
        
        for i in indices:
            t = torch.tensor([i] * item_rep.shape[0], device=device)
            with torch.no_grad():
                noise_x_t = self.p_sample(item_rep, noise_x_t, t, mask_seq)
        
        return noise_x_t
    
    def forward(self, item_rep: torch.Tensor, item_tag: torch.Tensor, mask_seq: torch.Tensor):
        """
        训练前向传播
        
        Args:
            item_rep: [B, L, D] 物品序列embedding
            item_tag: [B, D] 目标物品embedding
            mask_seq: [B, L] 序列掩码，1表示有效位置
        
        Returns:
            x_0: [B, D] 预测的目标embedding
            item_rep_out: [B, L, D] 去噪后的序列表示
            weights: [B] 采样权重
            t: [B] 采样的时间步
        """
        noise = torch.randn_like(item_tag)
        t, weights = self.schedule_sampler.sample(item_rep.shape[0], item_tag.device)
        
        x_t = self.q_sample(item_tag, t, noise=noise)
        x_0, item_rep_out = self.xstart_model(item_rep, x_t, self._scale_timesteps(t), mask_seq)
        
        return x_0, item_rep_out, weights, t


# ===================== DiffuRec Model =====================

class DiffuRec(SequentialRecommender):
    """
    DiffuRec: 基于扩散模型的序列推荐
    支持可插拔的语义embedding模块
    """
    
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        
        # 模型参数
        self.embedding_size = config.get("embedding_size", 128)  # 扩散模型数据维度
        self.num_blocks = config.get("num_blocks", 4)
        self.diffusion_steps = config.get("diffusion_steps", 32)
        self.noise_schedule = config.get("noise_schedule", "trunc_lin")
        self.lambda_uncertainty = config.get("lambda_uncertainty", 0.001)
        self.schedule_sampler_name = config.get("schedule_sampler_name", "lossaware")
        self.rescale_timesteps = config.get("rescale_timesteps", True)
        self.dropout = config.get("dropout", 0.1)
        self.emb_dropout = config.get("emb_dropout", 0.3)
        
        # 可插拔的物品嵌入模块
        self.embedding_type = config.get("embedding_type", "id")
        self._init_item_embedding(config, dataset)
        
        # 获取embedding模块的实际输出维度
        actual_emb_dim = getattr(self.item_embedding, 'embedding_dim', self.embedding_size)
        
        # Embedding层 - 使用实际的embedding输出维度
        self.embed_dropout = nn.Dropout(self.emb_dropout)
        self.LayerNorm = LayerNorm(actual_emb_dim)
        
        # 扩散模块 - 使用实际的embedding输出维度
        self.diffu = DiffuRecCore(
            hidden_size=actual_emb_dim,
            diffusion_steps=self.diffusion_steps,
            noise_schedule=self.noise_schedule,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
            lambda_uncertainty=self.lambda_uncertainty,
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
        from ..embedding import ItemEmbedding, create_embedding
        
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
    
    def forward(self, interaction: Dict[str, torch.Tensor], train_flag: bool = True):
        """
        前向传播
        
        Args:
            interaction: 交互数据字典
            train_flag: 是否为训练模式
        
        Returns:
            scores: 预测分数（未使用）
            rep_diffu: 扩散后的表示
            weights: 采样权重
            t: 时间步
        """
        item_seq = interaction[self.ITEM_SEQ]  # [B, L]
        target_item = interaction[self.POS_ITEM_ID]  # [B]
        
        # 获取物品embedding（使用可插拔embedding模块）
        item_embs = self.item_embedding(item_seq)  # [B, L, D]
        item_embs = self.embed_dropout(item_embs)
        item_embs = self.LayerNorm(item_embs)
        
        # 计算掩码（1表示有效位置）
        mask_seq = (item_seq > 0).float()
        
        if train_flag:
            tag_emb = self.item_embedding(target_item)  # [B, D]
            rep_diffu, rep_item, weights, t = self.diffu(item_embs, tag_emb, mask_seq)
            return None, rep_diffu, weights, t
        else:
            noise_x_t = torch.randn_like(item_embs[:, -1, :])
            rep_diffu = self.diffu.reverse_p_sample(item_embs, noise_x_t, mask_seq)
            return None, rep_diffu, None, None
    
    def diffu_rep_pre(self, rep_diffu: torch.Tensor) -> torch.Tensor:
        """计算预测分数"""
        all_item_emb = self.item_embedding.get_all_embeddings()  # [n_items, D]
        scores = torch.matmul(rep_diffu, all_item_emb.t())
        return scores
    
    def calculate_loss(self, interaction: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算训练损失
        
        Returns:
            loss: 用于反向传播的总损失
            loss_info: 各个loss的详细信息，用于展示
        """
        target_item = interaction[self.POS_ITEM_ID]  # [B]
        
        _, rep_diffu, weights, t = self.forward(interaction, train_flag=True)
        scores = self.diffu_rep_pre(rep_diffu)
        
        # 交叉熵损失
        ce_loss = self.loss_ce(scores, target_item)
        
        # 总损失
        loss = ce_loss
        
        # 更新损失感知采样器（如果使用）
        if hasattr(self.diffu.schedule_sampler, 'update_with_all_losses'):
            with torch.no_grad():
                per_sample_loss = F.cross_entropy(scores, target_item, reduction='none')
                self.diffu.schedule_sampler.update_with_all_losses(t, per_sample_loss)
        
        # 构建loss信息
        loss_info = {
            "ce": ce_loss.item(),
        }
        
        return loss, loss_info
    
    def predict(self, interaction: Dict[str, torch.Tensor]) -> torch.Tensor:
        """预测单个目标物品的分数"""
        target_item = interaction[self.POS_ITEM_ID]  # [B]
        
        _, rep_diffu, _, _ = self.forward(interaction, train_flag=False)
        scores = self.diffu_rep_pre(rep_diffu)
        
        # 获取目标物品的分数
        batch_size = target_item.shape[0]
        score = scores[torch.arange(batch_size, device=scores.device), target_item]
        
        return score
    
    def full_sort_predict(self, interaction: Dict[str, torch.Tensor]) -> torch.Tensor:
        """预测所有物品的分数"""
        _, rep_diffu, _, _ = self.forward(interaction, train_flag=False)
        scores = self.diffu_rep_pre(rep_diffu)
        
        return scores
