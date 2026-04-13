"""
Training script for Language-Guided Tokenizer (LG-Tok-Sign).

Uses SOKE's H2SDataModule for data loading (stage='vae' for raw motion).
Custom validation dataset to avoid SOKE's data leakage issue.

Usage:
    CUDA_VISIBLE_DEVICES=0 python train_lg_tokenizer.py \
        --cfg configs/lg_tokenizer.yaml --nodebug

    # Resume:
    CUDA_VISIBLE_DEVICES=0 python train_lg_tokenizer.py \
        --cfg configs/lg_tokenizer.yaml --nodebug \
        --resume experiments/lg_tokenizer/checkpoints/last.ckpt
"""

import os
import sys
import gzip
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from copy import deepcopy
from torch.utils.data import Dataset, DataLoader
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

# PyTorch 2.6+ compat
_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, 'weights_only': False})

from lg_tokenizer import LGTokenizerModel, LGTokenizerLoss


# =============================================================================
# Validation Dataset (bypass SOKE's data leakage)
# =============================================================================

class ValMotionDataset(Dataset):
    """Loads val/test split raw motion + text directly from SOKE data files."""

    def __init__(self, cfg, split='val'):
        self.split = split
        h2s_cfg = cfg.DATASET.H2S
        self.dataset_name = h2s_cfg.DATASET_NAME
        self.h2s_root = h2s_cfg.ROOT
        self.csl_root = h2s_cfg.CSL_ROOT
        self.phoenix_root = h2s_cfg.PHOENIX_ROOT
        self.max_len = h2s_cfg.MAX_MOTION_LEN
        self.min_len = h2s_cfg.MIN_MOTION_LEN
        self.unit_length = h2s_cfg.UNIT_LEN

        # Load mean/std for normalization
        self.mean = torch.load(h2s_cfg.MEAN_PATH, map_location='cpu')
        self.std = torch.load(h2s_cfg.STD_PATH, map_location='cpu')
        if self.mean.shape[-1] == 179:
            self.mean = self.mean[..., (3 + 3 * 11):]
            self.mean = torch.cat([self.mean[..., :-20], self.mean[..., -10:]], dim=-1)
            self.std = self.std[..., (3 + 3 * 11):]
            self.std = torch.cat([self.std[..., :-20], self.std[..., -10:]], dim=-1)

        self.all_data = []
        self._load_annotations()
        print(f"[ValMotionDataset] {split}: {len(self.all_data)} samples")

    def _load_annotations(self):
        import pandas as pd
        from mGPT.data.humanml.load_data import (
            load_h2s_sample, load_csl_sample, load_phoenix_sample
        )
        self._load_fn = {
            'how2sign': load_h2s_sample,
            'csl': load_csl_sample,
            'phoenix': load_phoenix_sample,
        }
        self._data_roots = {
            'how2sign': self.h2s_root,
            'csl': self.csl_root,
            'phoenix': self.phoenix_root,
        }

        split = self.split

        if 'how2sign' in self.dataset_name:
            csv_path = os.path.join(self.h2s_root, split, 're_aligned',
                                    f'how2sign_realigned_{split}_preprocessed_fps.csv')
            if os.path.exists(csv_path):
                csv = pd.read_csv(csv_path)
                csv['DURATION'] = csv['END_REALIGNED'] - csv['START_REALIGNED']
                csv = csv[csv['DURATION'] < 30].reset_index(drop=True)
                for idx in range(len(csv)):
                    name = csv['SENTENCE_NAME'].iloc[idx]
                    text = str(csv['SENTENCE'].iloc[idx])
                    self.all_data.append({
                        'name': name, 'text': text, 'src': 'how2sign',
                        'csv_row': csv.iloc[idx],
                    })

        if 'csl' in self.dataset_name:
            ann_file = 'csl_clean.val' if split == 'val' else f'csl_clean.{split}'
            ann_path = os.path.join(self.csl_root, ann_file)
            if os.path.exists(ann_path):
                with gzip.open(ann_path, 'rb') as f:
                    anns = pickle.load(f)
                for ann in anns:
                    ann = deepcopy(ann)
                    ann['src'] = 'csl'
                    self.all_data.append(ann)

        if 'phoenix' in self.dataset_name:
            ann_file = 'phoenix14t.dev' if split == 'val' else f'phoenix14t.{split}'
            ann_path = os.path.join(self.phoenix_root, ann_file)
            if os.path.exists(ann_path):
                with gzip.open(ann_path, 'rb') as f:
                    anns = pickle.load(f)
                for ann in anns:
                    ann = deepcopy(ann)
                    ann['src'] = 'phoenix'
                    self.all_data.append(ann)

    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, idx):
        sample = self.all_data[idx]
        src = sample['src']
        name = sample['name']
        text = sample.get('text', '')

        try:
            if src == 'how2sign':
                from mGPT.data.humanml.load_data import load_h2s_sample
                clip_poses, _, _, _ = load_h2s_sample(sample, self.h2s_root)
            elif src == 'csl':
                from mGPT.data.humanml.load_data import load_csl_sample
                clip_poses, _, _, _ = load_csl_sample(sample, self.csl_root)
            elif src == 'phoenix':
                from mGPT.data.humanml.load_data import load_phoenix_sample
                clip_poses, _, _, _ = load_phoenix_sample(sample, self.phoenix_root)
            else:
                return None
        except Exception:
            return None

        if clip_poses is None:
            return None

        # Normalize
        clip_poses = (clip_poses - self.mean.numpy()) / (self.std.numpy() + 1e-10)
        m_length = clip_poses.shape[0]

        # Length clipping
        if m_length < self.min_len:
            idx_arr = np.linspace(0, m_length - 1, num=self.min_len, dtype=int)
            clip_poses = clip_poses[idx_arr]
        elif m_length > self.max_len:
            idx_arr = np.linspace(0, m_length - 1, num=self.max_len, dtype=int)
            clip_poses = clip_poses[idx_arr]
        else:
            m_length = (m_length // self.unit_length) * self.unit_length
            start = (clip_poses.shape[0] - m_length) // 2
            clip_poses = clip_poses[start:start + m_length]

        m_length = clip_poses.shape[0]

        return {
            'motion': torch.from_numpy(clip_poses).float(),
            'text': text,
            'length': m_length,
            'name': name,
            'src': src,
        }


def val_collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    texts = [b['text'] for b in batch]
    lengths = [b['length'] for b in batch]
    names = [b['name'] for b in batch]
    srcs = [b['src'] for b in batch]

    max_len = max(lengths)
    B = len(batch)
    padded = torch.zeros(B, max_len, 133)
    for i, b in enumerate(batch):
        T = b['length']
        padded[i, :T] = b['motion'][:T]

    return {
        'motion': padded,
        'text': texts,
        'length': lengths,
        'name': names,
        'src': srcs,
    }


# =============================================================================
# SOKE train dataloader wrapper
# =============================================================================

def wrap_soke_batch(batch):
    """Convert SOKE's tuple batch to dict format."""
    if isinstance(batch, dict):
        return batch
    # SOKE vae stage returns tuple:
    # (text/name, poses, length, ..., src)
    # The exact format depends on the dataset class
    if isinstance(batch, (list, tuple)):
        return {
            'text': batch[0] if isinstance(batch[0], list) else [batch[0]],
            'motion': batch[1],
            'length': batch[2].tolist() if hasattr(batch[2], 'tolist') else list(batch[2]),
            'src': batch[-1] if isinstance(batch[-1], list) else ['unknown'],
        }
    return batch


# =============================================================================
# Lightning Module
# =============================================================================

class LGTokenizerLitModule(pl.LightningModule):
    def __init__(self, model, loss_fn, cfg):
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.cfg = cfg
        self.save_hyperparameters(ignore=['model', 'loss_fn'])

    def training_step(self, batch, batch_idx):
        batch = wrap_soke_batch(batch)
        motion = batch['motion']
        texts = batch['text']
        lengths = batch['length']

        output = self.model(motion, texts, lengths)
        losses = self.loss_fn(output, lengths)

        self.log('train/loss', losses['loss'], prog_bar=True, sync_dist=True)
        self.log('train/recon', losses['recon_loss'], sync_dist=True)
        self.log('train/vel', losses['vel_loss'], sync_dist=True)
        self.log('train/commit', losses['commit_loss'], sync_dist=True)
        self.log('train/usage_body', output['usage_body'], sync_dist=True)
        self.log('train/usage_lhand', output['usage_lhand'], sync_dist=True)
        self.log('train/usage_rhand', output['usage_rhand'], sync_dist=True)

        return losses['loss']

    def validation_step(self, batch, batch_idx):
        if batch is None:
            return
        motion = batch['motion']
        texts = batch['text']
        lengths = batch['length']

        # With text
        output = self.model(motion, texts, lengths)
        losses = self.loss_fn(output, lengths)

        # Without text (text_recon_gap metric)
        null_texts = [''] * len(texts)
        output_null = self.model(motion, null_texts, lengths)
        losses_null = self.loss_fn(output_null, lengths)

        text_recon_gap = losses_null['recon_loss'] - losses['recon_loss']

        bs = motion.shape[0]
        self.log('val/loss', losses['loss'], prog_bar=True, sync_dist=True, batch_size=bs)
        self.log('val/recon', losses['recon_loss'], prog_bar=True, sync_dist=True, batch_size=bs)
        self.log('val/vel', losses['vel_loss'], sync_dist=True, batch_size=bs)
        self.log('val/commit', losses['commit_loss'], sync_dist=True, batch_size=bs)
        self.log('val/body_loss', losses['body_loss'], sync_dist=True, batch_size=bs)
        self.log('val/lhand_loss', losses['lhand_loss'], sync_dist=True, batch_size=bs)
        self.log('val/rhand_loss', losses['rhand_loss'], sync_dist=True, batch_size=bs)
        self.log('val/usage_body', output['usage_body'], sync_dist=True, batch_size=bs)
        self.log('val/usage_lhand', output['usage_lhand'], sync_dist=True, batch_size=bs)
        self.log('val/usage_rhand', output['usage_rhand'], sync_dist=True, batch_size=bs)
        self.log('val/text_recon_gap', text_recon_gap, prog_bar=True, sync_dist=True, batch_size=bs)

    def configure_optimizers(self):
        opt_cfg = self.cfg.TRAIN.OPTIM.params
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=opt_cfg.lr,
            betas=tuple(opt_cfg.betas),
            weight_decay=opt_cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg.TRAIN.END_EPOCH,
            eta_min=self.cfg.TRAIN.LR_SCHEDULER.params.get('eta_min', 1e-6),
        )
        return [optimizer], [{'scheduler': scheduler, 'interval': 'epoch'}]


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, required=True)
    parser.add_argument('--nodebug', action='store_true')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--use_gpus', type=str, default=None)
    args, _ = parser.parse_known_args()

    # GPU setup
    if args.use_gpus is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.use_gpus
    else:
        _tmp = OmegaConf.load(args.cfg)
        if hasattr(_tmp, 'USE_GPUS'):
            os.environ['CUDA_VISIBLE_DEVICES'] = str(_tmp.USE_GPUS)

    # Load config via SOKE
    sys.argv = [sys.argv[0], '--cfg', args.cfg]
    if args.nodebug:
        sys.argv.append('--nodebug')

    from mGPT.config import parse_args
    from mGPT.data.build_data import build_data

    cfg = parse_args(phase="train")
    pl.seed_everything(cfg.SEED_VALUE)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    print("=" * 60)
    print(f"  LG-Tokenizer Training")
    print(f"  Dataset: {cfg.DATASET.H2S.DATASET_NAME}")
    print(f"  Epochs: {cfg.TRAIN.END_EPOCH}")
    print(f"  Batch: {cfg.TRAIN.BATCH_SIZE}")
    print("=" * 60)

    # ── Train dataloader (SOKE's, stage='vae') ──
    original_stage = cfg.TRAIN.STAGE
    cfg.TRAIN.STAGE = 'vae'
    datamodule = build_data(cfg)
    datamodule.setup(stage='fit')
    train_loader = datamodule.train_dataloader()
    cfg.TRAIN.STAGE = original_stage
    print(f"[Train] SOKE dataloader: {len(train_loader.dataset)} samples")

    # ── Val dataloader (custom) ──
    val_dataset = ValMotionDataset(cfg, split='val')
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.EVAL.BATCH_SIZE,
        shuffle=False, num_workers=4,
        collate_fn=val_collate_fn, drop_last=False,
    )

    # ── Model ──
    lg_cfg = cfg.get('LG_TOKENIZER', OmegaConf.create({}))
    model = LGTokenizerModel(
        text_model_name=lg_cfg.get('TEXT_MODEL', 'xlm-roberta-base'),
        freeze_text_encoder=lg_cfg.get('FREEZE_TEXT', False),
        motion_dim=133,
        d_model=lg_cfg.get('D_MODEL', 512),
        n_heads=lg_cfg.get('N_HEADS', 8),
        enc_layers=lg_cfg.get('ENC_LAYERS', 6),
        dec_layers=lg_cfg.get('DEC_LAYERS', 6),
        ff_dim=lg_cfg.get('FF_DIM', 2048),
        dropout=lg_cfg.get('DROPOUT', 0.1),
        max_motion_len=cfg.DATASET.H2S.MAX_MOTION_LEN,
        down_factor=cfg.DATASET.H2S.UNIT_LEN,
        num_codes=lg_cfg.get('NUM_CODES', 512),
        vq_commitment=lg_cfg.get('VQ_COMMITMENT', 0.25),
        lang_drop_prob=lg_cfg.get('LANG_DROP_PROB', 0.2),
    )

    loss_fn = LGTokenizerLoss(
        lambda_rec=lg_cfg.get('LAMBDA_REC', 1.0),
        lambda_vel=lg_cfg.get('LAMBDA_VEL', 0.5),
        lambda_commit=lg_cfg.get('LAMBDA_COMMIT', 0.02),
        lambda_part_rec=lg_cfg.get('LAMBDA_PART_REC', 1.0),
    )

    lit_model = LGTokenizerLitModule(model, loss_fn, cfg)

    # ── Callbacks ──
    exp_dir = getattr(cfg, 'FOLDER_EXP', None) or f'experiments/{cfg.NAME}'
    os.makedirs(os.path.join(exp_dir, 'checkpoints'), exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(exp_dir, 'checkpoints'),
            filename='lg_tok-ep{epoch:03d}-val{val/loss:.4f}-gap{val/text_recon_gap:.4f}',
            monitor='val/loss', mode='min',
            save_top_k=3, save_last=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval='epoch'),
    ]

    # ── Logger ──
    pl_loggers = []
    for logger_name in cfg.LOGGER.TYPE:
        if logger_name == 'wandb':
            from pytorch_lightning.loggers import WandbLogger
            wandb_logger = WandbLogger(
                project=cfg.LOGGER.WANDB.params.project,
                name=cfg.NAME, save_dir=exp_dir,
            )
            pl_loggers.append(wandb_logger)

    # ── Train ──
    resume_path = args.resume or (cfg.TRAIN.RESUME if hasattr(cfg.TRAIN, 'RESUME') and cfg.TRAIN.RESUME else None)

    trainer = pl.Trainer(
        default_root_dir=exp_dir,
        max_epochs=cfg.TRAIN.END_EPOCH,
        accelerator='gpu', devices=1,
        precision='16-mixed',
        callbacks=callbacks,
        logger=pl_loggers if pl_loggers else True,
        val_check_interval=cfg.LOGGER.VAL_EVERY_STEPS,
        log_every_n_steps=10,
        gradient_clip_val=1.0,
    )

    trainer.fit(
        lit_model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=resume_path,
    )

    print(f"\nTraining complete. Checkpoints: {exp_dir}/checkpoints/")


if __name__ == '__main__':
    main()