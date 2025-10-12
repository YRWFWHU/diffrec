import torch
from torch import nn, Tensor

class TransformerConditioner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder_layers = nn.TransformerEncoderLayer(
            d_model=config["embedding_size"],
            nhead=config["conditioner_heads"],
            dim_feedforward=config["embedding_size"] * 4,
            dropout=config["conditioner_dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(self.encoder_layers, num_layers=config["conditioner_blocks"])

        # learnable positional embeddings
        self.positional_embeddings = nn.Embedding(
            num_embeddings=config["MAX_ITEM_LIST_LENGTH"],
            embedding_dim=config["embedding_size"]
        )

    def forward(self, item_seq_emb: Tensor, item_seq_len: Tensor) -> Tensor:
        B, L, D = item_seq_emb.shape
        item_seq_emb += self.positional_embeddings(torch.arange(L, device=item_seq_emb.device))

        padding_mask = torch.arange(L, device=item_seq_emb.device)[None, :] >= item_seq_len[:, None]
        idx = (item_seq_len - 1).clamp(min=0)  

        hidden_state = self.encoder(item_seq_emb, src_key_padding_mask=padding_mask)

        return hidden_state[:, idx, :]

class IdentityConditioner(nn.Module):
    def __init__(self, config):
        super().__init__()
        
    def forward(self, item_seq_emb: Tensor, item_seq_len: Tensor) -> Tensor:
        return item_seq_emb


def conditioner_builder(config):
    if config["conditioner_type"] == "transformer":
        return TransformerConditioner(config)
    elif config["conditioner_type"] == "identity":
        return IdentityConditioner(config)
    else:
        raise ValueError(f"Conditioner type {config['conditioner_type']} not supported")