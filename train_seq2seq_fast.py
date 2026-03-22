"""
Fast Seq2Seq training with precomputed latents.

Only runs: cached_text_hidden → mBart decoder → regression head → cached_gt_latent
No AE encoder, no mBart encoder per batch.

Usage:
    # Step 1: Precompute (one-time, ~10 min)
    CUDA_VISIBLE_DEVICES=1 python precompute_latents.py --cfg configs/generator_seq2seq.yaml --nodebug

    # Step 2: Fast training
    CUDA_VISIBLE_DEVICES=1 python train_seq2seq_fast.py --cfg configs/generator_seq2seq.yaml --nodebug
"""

import os
import sys
import glob
import torch
import numpy as np
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from mGPT.config import parse_args, instantiate_from_config
from mGPT.data.build_data import build_data
from mGPT.utils.logger import create_logger

from sign_generator_seq2seq import Seq2SeqLatentGenerator


# =============================================================================
# Cached Dataset — loads precomputed .npz files
# =============================================================================

class CachedLatentDataset(Dataset):
    """Loads precomputed GT latents and mBart encoder outputs from .npz files."""
    
    def __init__(self, cache_dir, split='train'):
        self.split_dir = os.path.join(cache_dir, split)
        # Search recursively (files are in src subfolders: train/how2sign/xxx.npz)
        self.files = sorted(glob.glob(os.path.join(self.split_dir, '**', '*.npz'), recursive=True))
        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npz files in {self.split_dir} (searched recursively)")
        print(f"[CachedLatentDataset] {split}: {len(self.files)} samples from {self.split_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx], allow_pickle=True)
        return {
            'gt_latent': torch.from_numpy(data['gt_latent']).float(),    # (32, 256)
            'text_hidden': torch.from_numpy(data['text_hidden']).float(),  # (S, 1024)
            'text_mask': torch.from_numpy(data['text_mask']).long(),       # (S,)
            'length': int(data['length'][0]),
            'text': str(data['text'][0]),
            'src': str(data['src'][0]),
        }


def cached_collate(batch):
    """Collate for CachedLatentDataset — pads text_hidden to max length in batch."""
    gt_latents = torch.stack([b['gt_latent'] for b in batch])       # (B, 32, 256)
    lengths = [b['length'] for b in batch]
    texts = [b['text'] for b in batch]
    srcs = [b['src'] for b in batch]
    
    # Pad text_hidden to max seq length
    max_text_len = max(b['text_hidden'].shape[0] for b in batch)
    text_dim = batch[0]['text_hidden'].shape[1]
    
    text_hiddens = torch.zeros(len(batch), max_text_len, text_dim)
    text_masks = torch.zeros(len(batch), max_text_len, dtype=torch.long)
    
    for i, b in enumerate(batch):
        s_len = b['text_hidden'].shape[0]
        text_hiddens[i, :s_len] = b['text_hidden']
        text_masks[i, :s_len] = b['text_mask']
    
    return {
        'gt_latent': gt_latents,
        'text_hidden': text_hiddens,
        'text_mask': text_masks,
        'length': lengths,
        'text': texts,
        'src': srcs,
    }


# =============================================================================
# Fast Lightning Module — decoder only
# =============================================================================

class Seq2SeqFastLit(pl.LightningModule):
    """
    Fast training: only mBart decoder + regression head.
    No AE encoder, no mBart encoder per batch.
    """
    def __init__(self, cfg, datamodule=None):
        super().__init__()
        self.save_hyperparameters(ignore=['datamodule'])
        self.cfg = cfg
        
        gen_cfg = cfg.GENERATOR
        hot_cfg = cfg.HOT_QFORMER
        
        # Full model (for AE decoder at inference)
        self.model = Seq2SeqLatentGenerator(
            ae_checkpoint=gen_cfg.AE_CHECKPOINT,
            ae_motion_dim=hot_cfg.MOTION_DIM,
            ae_embed_dim=hot_cfg.EMBED_DIM,
            ae_num_queries=hot_cfg.NUM_QUERIES,
            ae_enc_depth=hot_cfg.ENC_DEPTH,
            ae_qformer_depth=hot_cfg.QFORMER_DEPTH,
            ae_dec_depth=hot_cfg.DEC_DEPTH,
            ae_num_heads=hot_cfg.ENC_NUM_HEADS,
            ae_max_seq_len=hot_cfg.MAX_SEQ_LEN,
            mbart_path=gen_cfg.MBART_PATH,
            freeze_mbart_encoder=True,      # always frozen in fast mode
            freeze_mbart_decoder=gen_cfg.get('FREEZE_MBART_DECODER', False),
            use_lora=gen_cfg.get('USE_LORA', False),
            lora_r=gen_cfg.get('LORA_R', 16),
            lora_alpha=gen_cfg.get('LORA_ALPHA', 32),
            lora_dropout=gen_cfg.get('LORA_DROPOUT', 0.05),
            freeze_ae=gen_cfg.FREEZE_AE,
        )
    
    def _fast_forward(self, batch):
        """
        Forward using cached data — no AE/mBart encoder.
        Only: decoder input prep → mBart decoder → regression head → loss
        """
        gt_latent = batch['gt_latent'].to(self.device)        # (B, 32, 256)
        text_hidden = batch['text_hidden'].to(self.device)     # (B, S, 1024)
        text_mask = batch['text_mask'].to(self.device)         # (B, S)
        B = gt_latent.shape[0]
        
        m = self.model
        
        # Prepare decoder input (teacher forcing, shift right)
        gt_projected = m.latent_to_mbart(gt_latent)            # (B, 32, 1024)
        gt_projected = gt_projected + m.latent_pos_embed
        
        bos = m.bos_embed.expand(B, -1, -1)                   # (B, 1, 1024)
        decoder_inputs = torch.cat([bos, gt_projected[:, :-1, :]], dim=1)  # (B, 32, 1024)
        
        # mBart decoder forward
        decoder = m.mbart.get_decoder()
        decoder_output = decoder(
            inputs_embeds=decoder_inputs,
            encoder_hidden_states=text_hidden,
            encoder_attention_mask=text_mask,
        )
        hidden = decoder_output.last_hidden_state              # (B, 32, 1024)
        
        # Regression head
        pred_latent = m.mbart_to_latent(hidden)                # (B, 32, 256)
        
        # Loss
        losses = {}
        losses['loss_latent'] = torch.nn.functional.smooth_l1_loss(pred_latent, gt_latent)
        
        with torch.no_grad():
            losses['per_token_l2'] = (pred_latent - gt_latent).norm(dim=-1).mean()
            losses['cosine_sim'] = torch.nn.functional.cosine_similarity(
                pred_latent.flatten(1), gt_latent.flatten(1)
            ).mean()
        
        losses['loss'] = losses['loss_latent']
        return losses

    def _shared_step(self, batch, stage='train'):
        losses = self._fast_forward(batch)
        for k, v in losses.items():
            if isinstance(v, torch.Tensor):
                self.log(f'{stage}/{k}', v, prog_bar=(k in ['loss', 'per_token_l2', 'cosine_sim']),
                         batch_size=batch['gt_latent'].shape[0], sync_dist=True)
        return losses['loss']

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, 'val')

    def configure_optimizers(self):
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in self.model.parameters())
        print(f"[Optimizer] Trainable: {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.1f}%)")
        
        optimizer = torch.optim.AdamW(
            trainable,
            lr=self.cfg.TRAIN.OPTIM.params.lr,
            betas=list(self.cfg.TRAIN.OPTIM.params.betas),
            weight_decay=self.cfg.TRAIN.OPTIM.params.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg.TRAIN.END_EPOCH,
            eta_min=self.cfg.TRAIN.LR_SCHEDULER.params.eta_min,
        )
        return {'optimizer': optimizer,
                'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}


# =============================================================================
# Main
# =============================================================================

def main():
    # ---- GPU ----
    for i, arg in enumerate(sys.argv):
        if arg == '--cfg' and i + 1 < len(sys.argv):
            _tmp = OmegaConf.load(sys.argv[i + 1])
            if hasattr(_tmp, 'USE_GPUS'):
                os.environ['CUDA_VISIBLE_DEVICES'] = str(_tmp.USE_GPUS)
            break
    
    cfg = parse_args(phase="train")
    
    logger = create_logger(cfg, phase="train")
    logger.info(OmegaConf.to_yaml(cfg))
    
    pl.seed_everything(cfg.SEED_VALUE)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # ---- Loggers ----
    pl_loggers = []
    for loggerName in cfg.LOGGER.TYPE:
        if loggerName == 'wandb' and cfg.LOGGER.WANDB.params.project:
            pl_logger = instantiate_from_config(
                eval(f'cfg.LOGGER.{loggerName.upper()}'))
            pl_loggers.append(pl_logger)
    
    # ---- Callbacks ----
    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(cfg.FOLDER_EXP, 'checkpoints'),
            filename='seq2seq-fast-epoch{epoch:03d}-val{val/loss:.4f}',
            monitor='val/loss', mode='min', save_top_k=3,
            save_last=True, auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval='epoch'),
    ]
    
    # ---- Cached DataLoaders ----
    cache_dir = os.path.join(cfg.DATASET.H2S.ROOT, 'precomputed_latents')
    
    train_dataset = CachedLatentDataset(cache_dir, split='train')
    val_dataset = CachedLatentDataset(cache_dir, split='val')
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True,
        num_workers=cfg.TRAIN.NUM_WORKERS, collate_fn=cached_collate,
        drop_last=True, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.EVAL.BATCH_SIZE, shuffle=False,
        num_workers=cfg.TRAIN.NUM_WORKERS, collate_fn=cached_collate,
        pin_memory=True,
    )
    
    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)} (cached)")
    
    # ---- Model ----
    model = Seq2SeqFastLit(cfg=cfg)
    
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable params: {n_trainable:,}")
    
    # ---- Trainer ----
    trainer = pl.Trainer(
        default_root_dir=cfg.FOLDER_EXP,
        max_epochs=cfg.TRAIN.END_EPOCH,
        logger=pl_loggers,
        callbacks=callbacks,
        check_val_every_n_epoch=cfg.LOGGER.VAL_EVERY_STEPS,
        accelerator=cfg.ACCELERATOR,
        devices=cfg.DEVICE,
        num_nodes=cfg.NUM_NODES,
        strategy='auto',
        benchmark=False,
        deterministic=False,
        precision='bf16-mixed',   # mixed precision for extra speed
    )
    
    if cfg.TRAIN.RESUME:
        trainer.fit(model, train_dataloaders=train_loader,
                    val_dataloaders=val_loader, ckpt_path=cfg.TRAIN.RESUME)
    else:
        trainer.fit(model, train_dataloaders=train_loader,
                    val_dataloaders=val_loader)
    
    logger.info(f"Training complete. Outputs: {cfg.FOLDER_EXP}")


if __name__ == "__main__":
    main()