"""
Lightning module for Text-as-x0 Rectified Flow.
"""

import math
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from flow_model import TextPoseFlow


class FlowLitModule(pl.LightningModule):
    def __init__(self, cfg=None, latent_dim=256, num_tokens=32, text_dim=1024,
                 adapter_depth=2, flow_depth=6, num_heads=8,
                 mlp_ratio=4., dropout=0.1, cfg_drop=0.1,
                 train_noise_scale=0.5,
                 lr=1e-4, weight_decay=0.01, betas=(0.9, 0.99),
                 lr_min=1e-6, warmup_steps=1000, **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=['cfg'])
        self.cfg = cfg

        self.model = TextPoseFlow(
            latent_dim=latent_dim, num_tokens=num_tokens, text_dim=text_dim,
            adapter_depth=adapter_depth, flow_depth=flow_depth,
            num_heads=num_heads, mlp_ratio=mlp_ratio,
            dropout=dropout, cfg_drop=cfg_drop,
            train_noise_scale=train_noise_scale,
        )

    def _shared_step(self, batch, stage='train'):
        text_feat = batch['text_feat']
        text_mask = batch['text_mask']
        pose_latent = batch['pose_latent']

        loss, x_0_clean, v_pred, v_target = self.model(text_feat, text_mask, pose_latent)
        B = pose_latent.shape[0]
        self.log(f'{stage}/loss', loss, prog_bar=True, batch_size=B, sync_dist=True)

        if stage == 'train':
            with torch.no_grad():
                cos = F.cosine_similarity(
                    v_pred.reshape(-1, v_pred.shape[-1]),
                    v_target.reshape(-1, v_target.shape[-1]), dim=-1
                ).mean()
                init_dist = (pose_latent - x_0_clean).norm(dim=-1).mean()
            self.log(f'{stage}/cosine_sim', cos, batch_size=B)
            self.log(f'{stage}/init_dist', init_dist, batch_size=B)

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, 'val')

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.hparams.lr,
            betas=self.hparams.betas, weight_decay=self.hparams.weight_decay,
        )
        warmup = self.hparams.warmup_steps
        total = self.trainer.estimated_stepping_batches

        def lr_lambda(step):
            if step < warmup:
                return step / max(warmup, 1)
            progress = (step - warmup) / max(total - warmup, 1)
            return max(self.hparams.lr_min / self.hparams.lr,
                       0.5 * (1 + math.cos(progress * math.pi)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sched, 'interval': 'step'}}