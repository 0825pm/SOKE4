"""Lightning module for HoT-QFormer AE. Imports from hot_qformer_ae only."""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from hot_qformer_ae import HoTQFormerAutoEncoder, HoTQFormerLoss


class HoTQFormerLitModule(pl.LightningModule):
    def __init__(self, cfg, datamodule, motion_dim=133, embed_dim=256, num_queries=32,
                 enc_depth=4, qformer_depth=4, dec_depth=4, num_heads=8, max_seq_len=400,
                 mlp_ratio=4., drop_rate=0.1, attn_drop_rate=0., drop_path_rate=0.1,
                 lambda_rec=1.0, lambda_vel=0.5, lambda_latent=0.0, recons_loss='l1_smooth',
                 lr=2e-4, weight_decay=0.0, betas=(0.9, 0.99), lr_min=1e-6, **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=['datamodule', 'cfg'])
        self.cfg = cfg

        self.autoencoder = HoTQFormerAutoEncoder(
            motion_dim=motion_dim, embed_dim=embed_dim, num_queries=num_queries,
            enc_depth=enc_depth, enc_num_heads=num_heads,
            qformer_depth=qformer_depth, qformer_num_heads=num_heads,
            dec_depth=dec_depth, dec_num_heads=num_heads,
            max_seq_len=max_seq_len, mlp_ratio=mlp_ratio,
            drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, drop_path_rate=drop_path_rate)

        self.loss_fn = HoTQFormerLoss(lambda_rec=lambda_rec, lambda_vel=lambda_vel,
                                       lambda_latent=lambda_latent, recons_loss=recons_loss)

    def _shared_step(self, batch, stage='train'):
        motion, lengths = batch['motion'], batch['length']
        outputs = self.autoencoder(motion, lengths)
        losses = self.loss_fn(pred=outputs['motion_out'], target=motion,
                              latent=outputs['latent'], lengths=lengths)
        B = motion.shape[0]
        for k, v in losses.items():
            self.log(f'{stage}/{k}', v, prog_bar=(k == 'loss'), batch_size=B, sync_dist=True)
        if stage == 'train':
            z = outputs['latent']
            self.log(f'{stage}/latent_mean', z.mean(), batch_size=B)
            self.log(f'{stage}/latent_std', z.std(), batch_size=B)
        return losses['loss']

    def training_step(self, batch, batch_idx): return self._shared_step(batch, 'train')
    def validation_step(self, batch, batch_idx): return self._shared_step(batch, 'val')
    def test_step(self, batch, batch_idx): return self._shared_step(batch, 'test')

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.autoencoder.parameters(), lr=self.hparams.lr,
                                betas=self.hparams.betas, weight_decay=self.hparams.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg.TRAIN.END_EPOCH,
                                                          eta_min=self.hparams.lr_min)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'interval': 'epoch'}}

    @torch.no_grad()
    def reconstruct(self, motion, lengths=None):
        self.eval(); T = motion.shape[1]
        latent = self.autoencoder.encode(motion, lengths)
        return self.autoencoder.decode(latent, T), latent