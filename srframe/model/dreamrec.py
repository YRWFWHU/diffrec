"""
DreamRec: Diffusion-based Recommender with Classifier-Free Guidance
Implemented based on baseline: /home/weiyiran/code/baseline/DreamRec/
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import SequentialRecommender
from ..embedding import create_embedding, ItemEmbedding


def extract(a, t, x_shape):
    """Extract values from tensor a at indices t"""
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def exp_beta_schedule(timesteps, beta_min=0.1, beta_max=10):
    x = torch.linspace(1, 2 * timesteps + 1, timesteps)
    betas = 1 - torch.exp(-beta_min / timesteps - x * 0.5 * (beta_max - beta_min) / (timesteps * timesteps))
    return betas


def sqrt_beta_schedule(timesteps):
    betas = []
    for i in range(timesteps):
        t1 = i / timesteps
        t2 = (i + 1) / timesteps
        alpha_bar_t1 = 1 - np.sqrt(t1 + 0.0001)
        alpha_bar_t2 = 1 - np.sqrt(t2 + 0.0001)
        betas.append(min(1 - alpha_bar_t2 / alpha_bar_t1, 0.999))
    return torch.tensor(betas, dtype=torch.float32)


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)
        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        output = x.transpose(1, 2)
        output = self.w_2(F.relu(self.w_1(output)))
        output = output.transpose(1, 2)
        output = self.dropout(output)
        output = self.layer_norm(output + residual)
        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_units, num_heads, dropout_rate):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % num_heads == 0
        
        self.linear_q = nn.Linear(hidden_size, num_units)
        self.linear_k = nn.Linear(hidden_size, num_units)
        self.linear_v = nn.Linear(hidden_size, num_units)
        self.dropout = nn.Dropout(dropout_rate)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, queries, keys):
        Q = self.linear_q(queries)
        K = self.linear_k(keys)
        V = self.linear_v(keys)
        
        split_size = self.hidden_size // self.num_heads
        Q_ = torch.cat(torch.split(Q, split_size, dim=2), dim=0)
        K_ = torch.cat(torch.split(K, split_size, dim=2), dim=0)
        V_ = torch.cat(torch.split(V, split_size, dim=2), dim=0)
        
        matmul_output = torch.bmm(Q_, K_.transpose(1, 2)) / self.hidden_size ** 0.5
        
        key_mask = torch.sign(torch.abs(keys.sum(dim=-1))).repeat(self.num_heads, 1)
        key_mask_reshaped = key_mask.unsqueeze(1).repeat(1, queries.shape[1], 1)
        key_paddings = torch.ones_like(matmul_output) * (-2 ** 32 + 1)
        matmul_output_m1 = torch.where(torch.eq(key_mask_reshaped, 0), key_paddings, matmul_output)
        
        diag_vals = torch.ones_like(matmul_output[0, :, :])
        tril = torch.tril(diag_vals)
        causality_mask = tril.unsqueeze(0).repeat(matmul_output.shape[0], 1, 1)
        causality_paddings = torch.ones_like(causality_mask) * (-2 ** 32 + 1)
        matmul_output_m2 = torch.where(torch.eq(causality_mask, 0), causality_paddings, matmul_output_m1)
        
        matmul_output_sm = self.softmax(matmul_output_m2)
        
        query_mask = torch.sign(torch.abs(queries.sum(dim=-1))).repeat(self.num_heads, 1)
        query_mask = query_mask.unsqueeze(-1).repeat(1, 1, keys.shape[1])
        matmul_output_qm = matmul_output_sm * query_mask
        
        matmul_output_dropout = self.dropout(matmul_output_qm)
        output_ws = torch.bmm(matmul_output_dropout, V_)
        output = torch.cat(torch.split(output_ws, output_ws.shape[0] // self.num_heads, dim=0), dim=2)
        output_res = output + queries
        
        return output_res


class DreamRecDiffusion:
    """Diffusion process for DreamRec with Classifier-Free Guidance"""
    
    def __init__(self, timesteps, beta_schedule='exp', beta_start=0.0001, beta_end=0.02, w=2.0):
        self.timesteps = timesteps
        self.w = w  # CFG weight
        
        # Get beta schedule
        if beta_schedule == 'linear':
            self.betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        elif beta_schedule == 'exp':
            self.betas = exp_beta_schedule(timesteps)
        elif beta_schedule == 'cosine':
            self.betas = cosine_beta_schedule(timesteps)
        elif beta_schedule == 'sqrt':
            self.betas = sqrt_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        # Define alphas
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        
        # Calculations for diffusion q(x_t | x_{t-1})
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1. / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1. / self.alphas_cumprod - 1)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1. - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1. - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
    
    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion: add noise to x_start"""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(self, denoise_model, x_start, h, t, noise=None):
        """Calculate L2 loss - predict x_start from x_noisy"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_x = denoise_model(x_noisy, h, t)
        loss = F.mse_loss(x_start, predicted_x)
        
        return loss, predicted_x
    
    @torch.no_grad()
    def p_sample(self, model_forward, model_forward_uncon, x, h, t, t_index):
        """Single reverse diffusion step with CFG"""
        # Classifier-Free Guidance
        x_start = (1 + self.w) * model_forward(x, h, t) - self.w * model_forward_uncon(x, t)
        x_t = x
        
        model_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def sample(self, model_forward, model_forward_uncon, h, device):
        """Full reverse diffusion sampling"""
        x = torch.randn_like(h)
        
        for n in reversed(range(0, self.timesteps)):
            t = torch.full((h.shape[0],), n, device=device, dtype=torch.long)
            x = self.p_sample(model_forward, model_forward_uncon, x, h, t, n)
        
        return x


class DreamRec(SequentialRecommender):
    """
    DreamRec: Diffusion-based Sequential Recommender with Classifier-Free Guidance
    
    Key features:
    - MLP-based diffuser (instead of Transformer)
    - Classifier-Free Guidance for sampling
    - Predicts x_start (item embedding) directly
    - Uses L2 (MSE) loss
    - 支持可插拔的embedding模块（如AlphaFuse等）
    """
    
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        
        # Model parameters
        self.embedding_size = config.get('embedding_size', 128)  # 扩散模型数据维度
        self.dropout_rate = config.get('dropout', 0.1)
        self.diffuser_type = config.get('diffuser_type', 'mlp1')
        self.num_heads = config.get('num_heads', 1)
        
        # Diffusion parameters
        self.timesteps = config.get('diffusion_steps', 200)
        self.beta_schedule = config.get('noise_schedule', 'exp')
        self.beta_start = config.get('beta_start', 0.0001)
        self.beta_end = config.get('beta_end', 0.02)
        self.w = config.get('guidance_weight', 2.0)
        self.p = config.get('unconditional_prob', 0.1)
        
        # 可插拔的物品嵌入模块
        self.embedding_type = config.get("embedding_type", "id")
        self._init_item_embedding(config, dataset)
        
        # 获取embedding模块的实际输出维度
        actual_emb_dim = getattr(self.item_embedding, 'embedding_dim', self.embedding_size)
        self.actual_emb_dim = actual_emb_dim  # 保存用于forward中的维度计算
        
        # None embedding for unconditional generation
        self.none_embedding = nn.Embedding(
            num_embeddings=1,
            embedding_dim=actual_emb_dim
        )
        nn.init.normal_(self.none_embedding.weight, 0, 1)
        
        # Positional embeddings
        self.positional_embeddings = nn.Embedding(
            num_embeddings=self.max_seq_length,
            embedding_dim=actual_emb_dim
        )
        
        # Dropout
        self.emb_dropout = nn.Dropout(self.dropout_rate)
        
        # Layer norms - 使用实际的embedding输出维度
        self.ln_1 = nn.LayerNorm(actual_emb_dim)
        self.ln_2 = nn.LayerNorm(actual_emb_dim)
        self.ln_3 = nn.LayerNorm(actual_emb_dim)
        
        # Transformer layers - 使用实际的embedding输出维度
        self.mh_attn = MultiHeadAttention(
            actual_emb_dim, actual_emb_dim, self.num_heads, self.dropout_rate
        )
        self.feed_forward = PositionwiseFeedForward(
            actual_emb_dim, actual_emb_dim, self.dropout_rate
        )
        
        # Time step embedding - 使用实际的embedding输出维度
        self.step_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(actual_emb_dim),
            nn.Linear(actual_emb_dim, actual_emb_dim * 2),
            nn.GELU(),
            nn.Linear(actual_emb_dim * 2, actual_emb_dim),
        )
        
        # MLP Diffuser - 使用实际的embedding输出维度
        if self.diffuser_type == 'mlp1':
            self.diffuser = nn.Sequential(
                nn.Linear(actual_emb_dim * 3, actual_emb_dim)
            )
        elif self.diffuser_type == 'mlp2':
            self.diffuser = nn.Sequential(
                nn.Linear(actual_emb_dim * 3, actual_emb_dim * 2),
                nn.GELU(),
                nn.Linear(actual_emb_dim * 2, actual_emb_dim)
            )
        else:
            raise ValueError(f"Unknown diffuser type: {self.diffuser_type}")
        
        # Initialize diffusion process
        self.diffusion = DreamRecDiffusion(
            timesteps=self.timesteps,
            beta_schedule=self.beta_schedule,
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            w=self.w
        )
        
        self._init_weights()
        
        # Move to device
        self.to(self.device)
    
    def _init_item_embedding(self, config, dataset):
        """
        初始化物品embedding模块
        支持多种embedding类型：id, alphafuse, morec, whitenrec等
        """
        embedding_type = self.embedding_type
        
        if embedding_type == "id":
            # 标准ID embedding（注意DreamRec需要n_items+1）
            self.item_embedding = ItemEmbedding(
                num_items=self.n_items + 1,  # DreamRec需要额外的padding位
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
                "num_items": self.n_items + 1,  # DreamRec需要额外的padding位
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
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                if 'embedding' not in name:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(self, x, h, step):
        """Denoising forward with condition h"""
        t = self.step_mlp(step)
        res = self.diffuser(torch.cat((x, h, t), dim=1))
        return res
    
    def forward_uncon(self, x, step):
        """Denoising forward without condition (for CFG)"""
        batch_size = x.shape[0]
        h = self.none_embedding(torch.tensor([0], device=x.device))
        h = h.expand(batch_size, -1)
        
        t = self.step_mlp(step)
        res = self.diffuser(torch.cat((x, h, t), dim=1))
        return res
    
    def cacu_x(self, target):
        """Get target item embedding（支持可插拔embedding模块）"""
        return self.item_embedding(target)
    
    def cacu_h(self, item_seq, item_seq_len):
        """
        Encode history sequence with unconditional dropout for CFG training
        """
        batch_size = item_seq.shape[0]
        device = item_seq.device
        
        # Get embeddings（支持可插拔embedding模块）
        inputs_emb = self.item_embedding(item_seq)
        positions = torch.arange(self.max_seq_length, device=device)
        inputs_emb = inputs_emb + self.positional_embeddings(positions)
        seq = self.emb_dropout(inputs_emb)
        
        # Mask for padding
        mask = (item_seq != 0).float().unsqueeze(-1).to(device)
        seq = seq * mask
        
        # Transformer encoding
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out = ff_out * mask
        ff_out = self.ln_3(ff_out)
        
        # Extract last valid position
        gather_index = (item_seq_len - 1).view(-1, 1, 1).expand(-1, -1, self.actual_emb_dim)
        h = ff_out.gather(1, gather_index).squeeze(1)
        
        # Unconditional dropout for CFG training
        if self.training:
            mask1d = (torch.rand(batch_size, device=device) > self.p).float()
            mask1d = mask1d.view(batch_size, 1)
            mask = mask1d.expand(-1, self.actual_emb_dim)
            none_emb = self.none_embedding(torch.tensor([0], device=device))
            h = h * mask + none_emb * (1 - mask)
        
        return h
    
    def calculate_loss(self, interaction):
        """Calculate training loss"""
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        target = interaction[self.POS_ITEM_ID]
        
        device = item_seq.device
        batch_size = item_seq.shape[0]
        
        # Get target embedding and history encoding
        x_start = self.cacu_x(target)
        h = self.cacu_h(item_seq, item_seq_len)
        
        # Sample random timesteps
        t = torch.randint(0, self.timesteps, (batch_size,), device=device).long()
        
        # Calculate diffusion loss
        loss, predicted_x = self.diffusion.p_losses(self, x_start, h, t)
        
        loss_info = {
            'mse_loss': loss.item()
        }
        
        return loss, loss_info
    
    def predict(self, interaction):
        """Predict scores for all items"""
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        
        device = item_seq.device
        batch_size = item_seq.shape[0]
        
        # Get embeddings（支持可插拔embedding模块）
        inputs_emb = self.item_embedding(item_seq)
        positions = torch.arange(self.max_seq_length, device=device)
        inputs_emb = inputs_emb + self.positional_embeddings(positions)
        seq = self.emb_dropout(inputs_emb)
        
        # Mask for padding
        mask = (item_seq != 0).float().unsqueeze(-1).to(device)
        seq = seq * mask
        
        # Transformer encoding
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out = ff_out * mask
        ff_out = self.ln_3(ff_out)
        
        # Extract last valid position
        gather_index = (item_seq_len - 1).view(-1, 1, 1).expand(-1, -1, self.actual_emb_dim)
        h = ff_out.gather(1, gather_index).squeeze(1)
        
        # Sample from diffusion with CFG
        x = self.diffusion.sample(self.forward, self.forward_uncon, h, device)
        
        # Calculate scores（获取所有物品embedding）
        test_item_emb = self.item_embedding.get_all_embeddings()
        scores = torch.matmul(x, test_item_emb.transpose(0, 1))
        
        return scores
    
    def full_sort_predict(self, interaction):
        """Full sort prediction for evaluation"""
        return self.predict(interaction)
