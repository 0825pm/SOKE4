"""
PyTorch Lightning module for HoT-QFormer Autoencoder.

Integrates with SOKE's existing infrastructure:
  - H2SDataModule (dataloader)
  - humanml3d_collate (batch format)
  - SOKE's config system (yaml-based)
  - SOKE's training loop (train.py)
  
Batch format from SOKE dataloader (stage="vae"):
  {
    "motion":  (B, T, 133)  - padded SMPL-X params, normalized (43 body + 45 lhand + 45 rhand)
    "length":  list[int]    - actual lengths per sample
    "src":     list[str]    - dataset source ("how2sign", "csl", "phoenix")
    "text":    list[str]    - text captions (not used in AE training)
    "name":    list[str]    - sample names
  }
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from hot_qformer_ae import HoTQFormerAutoEncoder, HoTQFormerLoss


class HoTQFormerLitModule(pl.LightningModule):
    """Lightning wrapper for HoT-QFormer Autoencoder training."""
    
    def __init__(
        self,
        cfg,
        datamodule,
        # Model params
        motion_dim: int = 133,
        embed_dim: int = 256,
        num_queries: int = 32,
        enc_depth: int = 4,
        qformer_depth: int = 4,
        dec_depth: int = 4,
        num_heads: int = 8,
        max_seq_len: int = 400,
        mlp_ratio: float = 4.,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.1,
        # Loss params
        lambda_rec: float = 1.0,
        lambda_vel: float = 0.5,
        lambda_latent: float = 0.0,
        recons_loss: str = 'l1_smooth',
        # Optimizer params
        lr: float = 2e-4,
        weight_decay: float = 0.0,
        betas: tuple = (0.9, 0.99),
        lr_min: float = 1e-6,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['datamodule', 'cfg'])
        self.cfg = cfg
        self.datamodule = datamodule
        
        # Build model
        self.autoencoder = HoTQFormerAutoEncoder(
            motion_dim=motion_dim,
            embed_dim=embed_dim,
            num_queries=num_queries,
            enc_depth=enc_depth,
            enc_num_heads=num_heads,
            qformer_depth=qformer_depth,
            qformer_num_heads=num_heads,
            dec_depth=dec_depth,
            dec_num_heads=num_heads,
            max_seq_len=max_seq_len,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
        )
        
        # Build loss
        self.loss_fn = HoTQFormerLoss(
            lambda_rec=lambda_rec,
            lambda_vel=lambda_vel,
            lambda_latent=lambda_latent,
            recons_loss=recons_loss,
        )
        
        # For logging
        self.feats2joints = datamodule.feats2joints

    def forward(self, batch):
        motion = batch['motion']       # (B, T, 133)
        lengths = batch['length']      # list[int]
        
        outputs = self.autoencoder(motion, lengths)
        return outputs

    def _shared_step(self, batch, stage='train'):
        motion = batch['motion']       # (B, T, 133)
        lengths = batch['length']      # list[int]
        
        # Forward
        outputs = self.autoencoder(motion, lengths)
        
        # Loss
        losses = self.loss_fn(
            pred=outputs['motion_out'],
            target=motion,
            latent=outputs['latent'],
            lengths=lengths,
        )
        
        # Logging
        for k, v in losses.items():
            self.log(f'{stage}/{k}', v, prog_bar=(k == 'loss'),
                     batch_size=motion.shape[0], sync_dist=True)
        
        # Log latent statistics
        if stage == 'train':
            latent = outputs['latent']
            self.log(f'{stage}/latent_mean', latent.mean(), batch_size=motion.shape[0])
            self.log(f'{stage}/latent_std', latent.std(), batch_size=motion.shape[0])
        
        return losses['loss']

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, stage='train')

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, stage='val')

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, stage='test')

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.autoencoder.parameters(),
            lr=self.hparams.lr,
            betas=self.hparams.betas,
            weight_decay=self.hparams.weight_decay,
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg.TRAIN.END_EPOCH,
            eta_min=self.hparams.lr_min,
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
            }
        }

    @torch.no_grad()
    def reconstruct(self, motion, lengths=None):
        """Utility: encode→decode for evaluation."""
        self.eval()
        T = motion.shape[1]
        latent = self.autoencoder.encode(motion, lengths)
        recon = self.autoencoder.decode(latent, T)
        return recon, latent
