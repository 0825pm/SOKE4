"""
Training script for Rectified Flow: text → pose latent.

Usage:
    python train_flow.py --cfg configs/flow.yaml
    python train_flow.py --cfg configs/flow.yaml --batch_size 128 --gpu 1
"""

import os
import sys
import argparse
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, 'weights_only': kw.get('weights_only', False)})
torch.backends.cudnn.enabled = False
torch.set_float32_matmul_precision('medium')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, required=True)
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--resume', type=str, default=None)
    args, _ = parser.parse_known_args()

    cfg = OmegaConf.load(args.cfg)
    if args.gpu is not None:
        cfg.USE_GPUS = str(args.gpu)
    if args.batch_size is not None:
        cfg.TRAIN.BATCH_SIZE = args.batch_size

    os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg.USE_GPUS)
    pl.seed_everything(cfg.SEED_VALUE)

    # ---- Dataset ----
    from flow_dataset import FlowDataset, flow_collate

    print("[1/3] Loading precomputed features...")
    train_ds = FlowDataset(
        text_cache_path=cfg.DATA.TEXT_CACHE,
        pose_cache_path=cfg.DATA.POSE_CACHE,
        max_text_len=cfg.DATA.MAX_TEXT_LEN,
    )
    val_ds = FlowDataset(
        text_cache_path=cfg.DATA.get('TEXT_CACHE_VAL', cfg.DATA.TEXT_CACHE),
        pose_cache_path=cfg.DATA.get('POSE_CACHE_VAL', cfg.DATA.POSE_CACHE),
        max_text_len=cfg.DATA.MAX_TEXT_LEN,
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True,
        num_workers=cfg.TRAIN.NUM_WORKERS, collate_fn=flow_collate,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=False,
        num_workers=cfg.TRAIN.NUM_WORKERS, collate_fn=flow_collate,
        pin_memory=True,
    )
    print(f"  Train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_ds)} samples, {len(val_loader)} batches")

    # ---- Model ----
    from flow_lightning import FlowLitModule

    model_cfg = cfg.MODEL
    model = FlowLitModule(
        cfg=cfg,
        latent_dim=model_cfg.LATENT_DIM,
        num_tokens=model_cfg.NUM_TOKENS,
        text_dim=model_cfg.TEXT_DIM,
        adapter_depth=model_cfg.get('ADAPTER_DEPTH', 2),
        flow_depth=model_cfg.DEPTH,
        num_heads=model_cfg.NUM_HEADS,
        mlp_ratio=model_cfg.MLP_RATIO,
        dropout=model_cfg.DROPOUT,
        cfg_drop=model_cfg.CFG_DROP,
        train_noise_scale=model_cfg.get('TRAIN_NOISE_SCALE', 0.5),
        lr=cfg.TRAIN.LR,
        weight_decay=cfg.TRAIN.WEIGHT_DECAY,
        betas=tuple(cfg.TRAIN.BETAS),
        lr_min=cfg.TRAIN.LR_MIN,
        warmup_steps=cfg.TRAIN.WARMUP_STEPS,
    )

    n = sum(p.numel() for p in model.model.parameters())
    print(f"\n[2/3] Flow model: {n:,} params ({n/1e6:.1f}M)")

    # ---- Logger + Callbacks ----
    exp_dir = os.path.join('experiments/mgpt', cfg.NAME)
    os.makedirs(exp_dir, exist_ok=True)

    pl_loggers = []
    if 'wandb' in cfg.LOGGER.TYPE:
        from pytorch_lightning.loggers import WandbLogger
        pl_loggers.append(WandbLogger(
            project=cfg.LOGGER.WANDB.params.project,
            name=cfg.NAME,
            save_dir=exp_dir,
        ))

    from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(exp_dir, 'checkpoints'),
            filename='flow-epoch{epoch:03d}-val_loss{val/loss:.4f}',
            monitor='val/loss',
            mode='min',
            save_top_k=3,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval='step'),
    ]

    # ---- Trainer ----
    trainer = pl.Trainer(
        accelerator='gpu',
        devices=1,
        max_epochs=cfg.TRAIN.END_EPOCH,
        logger=pl_loggers if pl_loggers else None,
        callbacks=callbacks,
        default_root_dir=exp_dir,
        precision='bf16-mixed',
        gradient_clip_val=cfg.TRAIN.GRAD_CLIP,
        log_every_n_steps=20,
        val_check_interval=1.0,  # validate every epoch
    )

    # ---- Train ----
    print(f"\n[3/3] Starting training: {cfg.NAME}")
    print(f"  batch_size={cfg.TRAIN.BATCH_SIZE}, lr={cfg.TRAIN.LR}")
    print(f"  depth={model_cfg.DEPTH}, heads={model_cfg.NUM_HEADS}, cfg_drop={model_cfg.CFG_DROP}")
    print(f"  Euler steps={cfg.INFERENCE.NUM_STEPS}, CFG scale={cfg.INFERENCE.CFG_SCALE}")

    ckpt_path = args.resume or None
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader,
                ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()