import torch
from torch import nn, Tensor


class SinusoidalTimestepEmbedding(nn.Module):
    """
    生成扩散常用的 timestep 正弦嵌入（cos||sin，几何级数频率）。
    - dim: 输出维度
    - max_period: 控制最低频率（常用 10_000）
    """
    def __init__(self, dim: int, max_period: float = 10_000.0):
        super().__init__()
        assert dim > 0, "dim must be positive"
        self.dim = int(dim)
        self.max_period = torch.tensor(max_period)

        half = self.dim // 2
        freqs = torch.exp(
            -torch.log(self.max_period)
            * torch.arange(0, half, dtype=torch.float32)
            / half
        )  
        self.register_buffer("freqs", freqs)  # 会随 .to(device) 移动

    def forward(self, timesteps: Tensor) -> Tensor:
        """
        timesteps: [N] 1D，支持浮点（分数步）
        return:    [N, dim]
        """
        # [N, 1] * [1, half] -> [N, half]
        args = timesteps.float().unsqueeze(-1) * self.freqs.unsqueeze(0)

        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [N, 2*half]
        if self.dim % 2 == 1:
            pad = torch.zeros(emb.size(0), 1, device=emb.device, dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=-1)                      # [N, dim]
        return emb