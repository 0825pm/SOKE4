"""
Sign Language Latent Diffusion — Lightning Module

Training pipeline:
  1. text → frozen mBart encoder → mean pool → (B, 1024)
  2. GT latent (B, 32, 256) from precomputed HoT-QFormer AE
  3. DDPM forward: add noise to GT latent
  4. LightSignDenoiser predicts clean latent (or noise)
  5. Loss: MSE between prediction and target

Inference pipeline:
  1. text → mBart → (B, 1024)
  2. Sample from noise via UniPC/DDPM + CFG
  3. Denoised latent → frozen AE decoder + TRA → (B, T, 133) sign motion

Supports two data modes:
  A. Online: raw text + raw motion → encode on-the-fly (slow, flexible)
  B. Cached: precomputed {text_emb, gt_latent, length} from precompute_latents.py (fast)
"""

import os
import sys
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from diffusers import DDPMScheduler, UniPCMultistepScheduler

from light_sign_denoiser import LightSignDenoiser, lengths_to_mask


# =============================================================================
# Text Encoder Wrapper (mBart with mean pooling)
# =============================================================================

class MBartTextEncoder(nn.Module):
    """
    Frozen mBart encoder → mean-pooled text embedding (B, 1024).

    Wraps SOKE's mBart-large-cc25 encoder. Text is tokenized and encoded,
    then mean-pooled across non-padding positions to get a single vector.
    """
    def __init__(self, mbart_path="deps/mbart-h2s-csl-phoenix", freeze=True):
        super().__init__()
        from transformers import MBartModel, MBartTokenizer
        self.tokenizer = MBartTokenizer.from_pretrained(mbart_path)
        mbart = MBartModel.from_pretrained(mbart_path)
        self.encoder = mbart.encoder
        self.hidden_dim = mbart.config.d_model  # 1024

        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    @torch.no_grad()
    def forward(self, texts, device):
        """
        Args:
            texts: list of strings
            device: torch device
        Returns:
            dict with "text_emb": (B, 1024) pooled embedding
        """
        encoded = self.tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=128,
        ).to(device)

        hidden = self.encoder(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        ).last_hidden_state  # (B, S, 1024)

        # Mean pool over non-padding positions
        mask = encoded["attention_mask"].unsqueeze(-1).float()  # (B, S, 1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # (B, 1024)

        return {"text_emb": pooled}


# =============================================================================
# Cached Latent Dataset (precomputed GT latent + text embedding)
# =============================================================================

class CachedLatentDataset(Dataset):
    """
    Loads precomputed .npz files containing:
      - gt_latent: (32, 256)
      - text_hidden: (S, 1024) → we mean-pool to (1024,)
      - length: int (original motion length for TRA)
      - text: str (raw text, for logging)
    """
    def __init__(self, cache_dir, split="train"):
        super().__init__()
        self.files = sorted(glob.glob(
            os.path.join(cache_dir, split, "**", "*.npz"), recursive=True
        ))
        if not self.files:
            # Fallback: try flat directory
            self.files = sorted(glob.glob(
                os.path.join(cache_dir, split, "*.npz")
            ))
        print(f"[CachedLatentDataset] {split}: {len(self.files)} samples from {cache_dir}/{split}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx], allow_pickle=True)
        gt_latent = torch.from_numpy(data["gt_latent"]).float()      # (32, 256)

        # Mean-pool text hidden states → (1024,)
        text_hidden = torch.from_numpy(data["text_hidden"]).float()   # (S, 1024)
        text_emb = text_hidden.mean(dim=0)                            # (1024,)

        length = int(data["length"])
        text = str(data.get("text", ""))

        return {
            "gt_latent": gt_latent,
            "text_emb": text_emb,
            "length": length,
            "text": text,
        }


def cached_collate(batch):
    """Collate function for CachedLatentDataset."""
    return {
        "gt_latent": torch.stack([b["gt_latent"] for b in batch]),    # (B, 32, 256)
        "text_emb": torch.stack([b["text_emb"] for b in batch]),      # (B, 1024)
        "length": torch.tensor([b["length"] for b in batch]),          # (B,)
        "text": [b["text"] for b in batch],
    }


# =============================================================================
# CFG Helper
# =============================================================================

def replace_with_null(text_emb, prob=0.2):
    """
    Randomly replace text embeddings with zeros for classifier-free guidance.
    During training, with probability `prob`, set text_emb to zero vector.
    """
    if prob <= 0:
        return text_emb
    B = text_emb.shape[0]
    mask = torch.rand(B, device=text_emb.device) < prob
    text_emb = text_emb.clone()
    text_emb[mask] = 0.0
    return text_emb


# =============================================================================
# Lightning Module
# =============================================================================

class LightSignDiffusion(pl.LightningModule):
    """
    Sign Language Latent Diffusion with Light-T2M Mamba denoiser.

    Operates in the HoT-QFormer AE's latent space (32, 256).
    """
    def __init__(
        self,
        cfg,
        # Denoiser config
        motion_dim=256,
        max_motion_len=32,
        text_dim=1024,
        stage_dim="256*4",
        num_groups=16,
        patch_size=4,
        # Diffusion config
        num_train_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="sample",  # "sample" or "epsilon"
        # CFG config
        text_replace_prob=0.2,
        guidance_scale=4.0,
        # Inference config
        num_inference_steps=10,
        # AE config (for inference only)
        ae_checkpoint=None,
        # Training config
        lr=2e-4,
        weight_decay=0.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["cfg"])
        self.cfg = cfg

        # ---- Denoiser ----
        ssm_cfg = {"d_state": 16, "d_conv": 4, "expand": 2}
        self.denoiser = LightSignDenoiser(
            motion_dim=motion_dim,
            max_motion_len=max_motion_len,
            text_dim=text_dim,
            stage_dim=stage_dim,
            num_groups=num_groups,
            patch_size=patch_size,
            ssm_cfg=ssm_cfg,
            rms_norm=False,
            fused_add_norm=False,  # Safe default; set True if triton ops available
        )

        # ---- Noise schedulers ----
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_start=beta_start, beta_end=beta_end,
            beta_schedule=beta_schedule,
            variance_type="fixed_small",
            clip_sample=False,
            prediction_type=prediction_type,
        )
        self.sample_scheduler = UniPCMultistepScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_start=beta_start, beta_end=beta_end,
            beta_schedule=beta_schedule,
            solver_order=2,
            prediction_type="epsilon",
            thresholding=False,
        )
        self.sample_scheduler.set_timesteps(num_inference_steps)

        # ---- AE decoder (loaded lazily for inference) ----
        self.ae = None
        self.ae_checkpoint = ae_checkpoint

        # Log param count
        n_params = sum(p.numel() for p in self.denoiser.parameters() if p.requires_grad)
        print(f"[LightSignDiffusion] Denoiser trainable params: {n_params:,} ({n_params/1e6:.2f}M)")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.denoiser.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.99),
            weight_decay=self.hparams.weight_decay,
        )
        if hasattr(self.cfg, 'TRAIN') and hasattr(self.cfg.TRAIN, 'END_EPOCH'):
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.cfg.TRAIN.END_EPOCH, eta_min=1e-6
            )
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
        return optimizer

    # -----------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        gt_latent = batch["gt_latent"]                  # (B, 32, 256)
        text_emb = batch["text_emb"]                    # (B, 1024)
        B = gt_latent.shape[0]

        # CFG: randomly drop text conditioning
        text_emb = replace_with_null(text_emb, self.hparams.text_replace_prob)

        # Sample random timesteps
        timestep = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=self.device
        ).long()

        # Add noise
        noise = torch.randn_like(gt_latent)
        x_t = self.noise_scheduler.add_noise(gt_latent, noise, timestep)

        # Fixed-length mask (all True)
        mask = torch.ones(B, gt_latent.shape[1], dtype=torch.bool, device=self.device)

        # Predict
        text_dict = {"text_emb": text_emb}
        output = self.denoiser(x_t, mask, timestep, text_dict)

        # Loss
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = gt_latent
        else:
            raise ValueError(f"Unknown prediction_type: {pred_type}")

        loss = F.mse_loss(output, target)

        self.log("train/loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        gt_latent = batch["gt_latent"]
        text_emb = batch["text_emb"]
        B = gt_latent.shape[0]

        # No text dropping during validation
        timestep = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=self.device
        ).long()

        noise = torch.randn_like(gt_latent)
        x_t = self.noise_scheduler.add_noise(gt_latent, noise, timestep)
        mask = torch.ones(B, gt_latent.shape[1], dtype=torch.bool, device=self.device)

        text_dict = {"text_emb": text_emb}
        output = self.denoiser(x_t, mask, timestep, text_dict)

        pred_type = self.noise_scheduler.config.prediction_type
        target = noise if pred_type == "epsilon" else gt_latent
        loss = F.mse_loss(output, target)

        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        return loss

    # -----------------------------------------------------------------
    # Inference: full sampling loop with CFG
    # -----------------------------------------------------------------
    @torch.no_grad()
    def sample(self, text_emb, num_inference_steps=None):
        """
        Sample latent from noise using UniPC + classifier-free guidance.

        Args:
            text_emb: (B, 1024) text embedding
            num_inference_steps: override default step count

        Returns:
            pred_latent: (B, 32, 256) denoised latent
        """
        B = text_emb.shape[0]
        N = self.hparams.max_motion_len
        D = self.hparams.motion_dim

        if num_inference_steps is not None:
            self.sample_scheduler.set_timesteps(num_inference_steps)
        else:
            self.sample_scheduler.set_timesteps(self.hparams.num_inference_steps)

        # Start from pure noise
        pred_latent = torch.randn(B, N, D, device=self.device) * self.sample_scheduler.init_noise_sigma
        mask = torch.ones(B, N, dtype=torch.bool, device=self.device)

        # Prepare cond + uncond text (for CFG)
        uncond_emb = torch.zeros_like(text_emb)
        text_2x = torch.cat([text_emb, uncond_emb], dim=0)        # (2B, 1024)
        mask_2x = mask.repeat(2, 1)                                 # (2B, N)

        scale = self.hparams.guidance_scale
        pred_type = self.noise_scheduler.config.prediction_type

        for t in self.sample_scheduler.timesteps:
            t_batch = t.expand(2 * B).to(self.device)

            # Run denoiser on [cond; uncond]
            output = self.denoiser(
                pred_latent.repeat(2, 1, 1), mask_2x, t_batch,
                {"text_emb": text_2x}
            )

            # Apply CFG
            if pred_type == "epsilon":
                cond_eps, uncond_eps = output.chunk(2)
            elif pred_type == "sample":
                cond_x0, uncond_x0 = output.chunk(2)
                alpha_prod_t = self.sample_scheduler.alphas_cumprod[t]
                beta_prod_t = 1 - alpha_prod_t
                cond_eps = (pred_latent - alpha_prod_t ** 0.5 * cond_x0) / beta_prod_t ** 0.5
                uncond_eps = (pred_latent - alpha_prod_t ** 0.5 * uncond_x0) / beta_prod_t ** 0.5
            else:
                raise ValueError(f"Unknown prediction_type: {pred_type}")

            guided_eps = uncond_eps + scale * (cond_eps - uncond_eps)

            # Step
            pred_latent = self.sample_scheduler.step(
                guided_eps, t, pred_latent
            ).prev_sample.float()

        return pred_latent

    # -----------------------------------------------------------------
    # End-to-end generation: text → latent → motion
    # -----------------------------------------------------------------
    @torch.no_grad()
    def generate(self, text_emb, target_lengths=None):
        """
        Full generation: text_emb → diffusion sample → AE decode → motion.

        Args:
            text_emb: (B, 1024)
            target_lengths: (B,) target motion lengths for TRA recovery.
                           If None, uses default max length.

        Returns:
            motion: (B, T, 133) reconstructed sign motion
        """
        pred_latent = self.sample(text_emb)

        # Load AE decoder if not already
        if self.ae is None:
            self._load_ae()

        # Decode: latent (B, 32, 256) → motion (B, T, 133)
        if target_lengths is None:
            target_lengths = torch.full(
                (pred_latent.shape[0],), self.ae.max_seq_len,
                dtype=torch.long, device=self.device
            )

        motion = self.ae.decode(pred_latent, target_lengths)
        return motion

    def _load_ae(self):
        """Lazily load frozen HoT-QFormer AE for inference."""
        from hot_qformer_ae import HoTQFormerAutoEncoder

        ae_cfg = self.cfg.HOT_QFORMER if hasattr(self.cfg, 'HOT_QFORMER') else None
        if ae_cfg:
            self.ae = HoTQFormerAutoEncoder(
                motion_dim=ae_cfg.MOTION_DIM, embed_dim=ae_cfg.EMBED_DIM,
                num_queries=ae_cfg.NUM_QUERIES, enc_depth=ae_cfg.ENC_DEPTH,
                enc_num_heads=ae_cfg.ENC_NUM_HEADS,
                qformer_depth=ae_cfg.QFORMER_DEPTH,
                qformer_num_heads=ae_cfg.QFORMER_NUM_HEADS,
                dec_depth=ae_cfg.DEC_DEPTH, dec_num_heads=ae_cfg.DEC_NUM_HEADS,
                max_seq_len=ae_cfg.MAX_SEQ_LEN,
            )
        else:
            self.ae = HoTQFormerAutoEncoder()

        ckpt_path = self.ae_checkpoint or self.cfg.get("AE_CHECKPOINT", None)
        if ckpt_path and os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            sd = ckpt.get("state_dict", ckpt)
            ae_sd = {k.replace("autoencoder.", ""): v for k, v in sd.items()
                     if k.startswith("autoencoder.")}
            if not ae_sd:
                ae_sd = sd
            self.ae.load_state_dict(ae_sd, strict=False)
            print(f"[AE] Loaded from {ckpt_path}")

        self.ae.to(self.device).eval()
        for p in self.ae.parameters():
            p.requires_grad = False
