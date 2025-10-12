from torch import nn, Tensor

from .module import SinusoidalTimestepEmbedding

class TransformerDenoiser(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.repa_depth = config["repa_depth"]
        self.lambda_history = config["lambda_history"]
        self.lambda_x_t = config["lambda_x_t"]
        
        self.encoder_layers = nn.TransformerEncoderLayer(
            d_model=config["embedding_size"],
            nhead=config["denoiser_heads"],
            dim_feedforward=config["embedding_size"] * 4,
            dropout=config["denoiser_dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(self.encoder_layers, num_layers=config["denoiser_blocks"])

        self.t_embedding = nn.Sequential(
            SinusoidalTimestepEmbedding(config["embedding_size"]),
            nn.Linear(config["embedding_size"], 4 * config["embedding_size"]),
            nn.SiLU(),
            nn.Linear(4 * config["embedding_size"], config["embedding_size"]),
        )

        # learnable positional embeddings
        self.positional_embeddings = nn.Embedding(
            num_embeddings=config["MAX_ITEM_LIST_LENGTH"],
            embedding_dim=config["embedding_size"]
        )

    def forward(self, x_t: Tensor, timesteps: Tensor, condition: Tensor) -> Tensor:
        t_emb = self.t_embedding(timesteps)

        fused = condition * self.lambda_history + (t_emb + x_t).unsqueeze(1) * self.lambda_x_t

        for i, block in enumerate(self.encoder.layers):
            fused = block(fused)
            if (i + 1) == self.repa_depth:
                inter_rep = fused[:, -1, :]

        hidden_state = fused

        return hidden_state[:, -1, :], inter_rep


def denoiser_builder(config):
    if config["denoiser_type"] == "transformer":
        return TransformerDenoiser(config)
    else:
        raise ValueError(f"Denoiser type {config['denoiser_type']} not supported")