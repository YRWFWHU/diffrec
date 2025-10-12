from recbole.model.abstract_recommender import SequentialRecommender
from recbole.utils import InputType
from recbole.data.dataset.sequential_dataset import SequentialDataset
from recbole.config.configurator import Config
from diffusers import DDPMScheduler
from torch import nn
import torch

from .diffusion.denoiser import denoiser_builder
from .diffusion.conditioner import conditioner_builder
from .diffusion.embedding import embedding_builder
from .diffusion.loss import DreamRecLoss


class DreamRec(SequentialRecommender, nn.Module):

    input_type = InputType.POINTWISE

    def __init__(self, config: Config, dataset: SequentialDataset):
        super().__init__(config, dataset)

        self.denoiser = denoiser_builder(config).to(config["device"])
        self.conditioner = conditioner_builder(config).to(config["device"])
        self.item_embedding = embedding_builder(config, dataset).to(config["device"])
        self.loss_fn = DreamRecLoss(config).to(config["device"])

        self.scheduler = DDPMScheduler(
            num_train_timesteps=config["diffusion_steps"],
            beta_start=config["beta_start"],
            beta_end=config["beta_end"],
            beta_schedule=config["noise_schedule"],
            prediction_type="sample",
        )

        self.cfg_dropout = config["cfg_dropout"]
        self.guidance_scale = config["guidance_scale"]
        self.embedding_size = config["embedding_size"]
        
        self.apply(self._init_weights)

        if "repa" in config["loss"]:
            if config["align_target"] == "semantic":
                self.align_emb = nn.Embedding.from_pretrained(torch.from_numpy(dataset.get_preload_weight("iid")).float()).to(config["device"])
            else:
                self.align_emb = self.item_embedding

            self.repa_flag = True
        else:
            self.repa_flag = False


    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    

    def calculate_loss(self, interaction) -> torch.Tensor:
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        target_items = interaction[self.POS_ITEM_ID]
        B, L = item_seq.shape

        # random drop for CFG unconditional generation
        drop_mask = (torch.rand(B, device=item_seq.device) < self.cfg_dropout).unsqueeze(1)     # [B, 1]
        pad_block = item_seq.new_full((B, L), fill_value=0)       # [B,L]
        item_seq = torch.where(drop_mask, pad_block, item_seq)  

        item_seq_len = torch.where(drop_mask.squeeze(1),
                                torch.zeros_like(item_seq_len),
                                item_seq_len)

        item_seq_emb = self.item_embedding(item_seq)
        target_emb = self.item_embedding(target_items)


        condition = self.conditioner(item_seq_emb, item_seq_len)

        timesteps = torch.randint(0, self.scheduler.config.num_train_timesteps, (B,), device=item_seq.device)
        noise = torch.randn_like(target_emb)
        noisy_target = self.scheduler.add_noise(target_emb, noise, timesteps)
        pred, latents = self.denoiser(noisy_target, timesteps, condition)

        if self.repa_flag:
            align_target = self.align_emb(target_items)
        else:
            align_target = None

        loss = self.loss_fn(pred_emb=pred, latents=latents, target_items=target_items, target_emb=target_emb, item_embeddings=self.item_embedding.weight, align_target=align_target)

        return loss


    def sample(self, item_seq: torch.Tensor, item_seq_len: torch.Tensor) -> torch.Tensor:
        item_seq_emb = self.item_embedding(item_seq)
        none_emb = self.item_embedding(torch.zeros_like(item_seq))
        none_seq_len = torch.zeros(item_seq_len.shape[0], device=item_seq.device)

        condition = self.conditioner(item_seq_emb, item_seq_len)
        uncondition = self.conditioner(none_emb, none_seq_len)

        x_t = torch.randn(item_seq_emb.size(0), self.embedding_size, device=item_seq.device)
        for t in self.scheduler.timesteps:
            timesteps = torch.full((item_seq_emb.size(0),), t, device=item_seq.device)
            uncond_pred, _ = self.denoiser(x_t, timesteps, uncondition)
            cond_pred, _ = self.denoiser(x_t, timesteps, condition)
            x_0_pred = (1 + self.guidance_scale) * cond_pred - self.guidance_scale * uncond_pred
            DDPM_output = self.scheduler.step(x_0_pred, t, x_t)
            x_t = DDPM_output.prev_sample
        return x_t

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        target_items = interaction[self.ITEM_ID]

        pred_emb = self.sample(item_seq, item_seq_len)
        target_emb = self.item_embedding(target_items)

        score = (pred_emb * target_emb).sum(dim=-1)
        return score

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]

        pred_emb = self.sample(item_seq, item_seq_len)
        score = torch.matmul(pred_emb, self.item_embedding.weight.transpose(0, 1))

        return score