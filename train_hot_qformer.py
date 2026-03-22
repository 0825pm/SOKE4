"""
Training script for HoT-QFormer Autoencoder.

Usage (from SOKE root):
    python train_hot_qformer.py --cfg configs/hot_qformer_ae.yaml

Hooks into SOKE's infrastructure:
    - mGPT.config.parse_args for config loading
    - mGPT.data.build_data for H2SDataModule
    - SOKE's existing data loading (H2SMotionDatasetVQ)
"""

import os
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf

from mGPT.config import parse_args, instantiate_from_config
from mGPT.data.build_data import build_data
from mGPT.utils.logger import create_logger

# Import our modules
from hot_qformer_ae import HoTQFormerAutoEncoder, HoTQFormerLoss
from lightning_module import HoTQFormerLitModule


def main():
    # ---- Set GPU before anything touches CUDA ----
    # Parse just the --cfg arg to read USE_GPUS early
    import sys
    for i, arg in enumerate(sys.argv):
        if arg == '--cfg' and i + 1 < len(sys.argv):
            from omegaconf import OmegaConf
            _tmp = OmegaConf.load(sys.argv[i + 1])
            if hasattr(_tmp, 'USE_GPUS'):
                os.environ['CUDA_VISIBLE_DEVICES'] = str(_tmp.USE_GPUS)
            break
    
    # ---- Config ----
    cfg = parse_args(phase="train")
    
    # Override stage to use VAE-style dataloader (returns raw motion)
    original_stage = cfg.TRAIN.STAGE
    cfg.TRAIN.STAGE = "vae"
    
    # ---- Logger ----
    logger = create_logger(cfg, phase="train")
    logger.info(OmegaConf.to_yaml(cfg))
    
    # ---- Seed ----
    pl.seed_everything(cfg.SEED_VALUE)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # ---- Metric Logger ----
    pl_loggers = []
    for loggerName in cfg.LOGGER.TYPE:
        if loggerName == 'wandb' and cfg.LOGGER.WANDB.params.project:
            pl_logger = instantiate_from_config(
                eval(f'cfg.LOGGER.{loggerName.upper()}'))
            pl_loggers.append(pl_logger)
    
    # ---- Callbacks (custom — SOKE's build_callbacks monitors MPJPE metrics we don't have) ----
    from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(cfg.FOLDER_EXP, 'checkpoints'),
            filename='hot_qformer_ae-epoch{epoch:03d}-val_loss{val/loss:.4f}',
            monitor='val/loss',
            mode='min',
            save_top_k=3,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval='epoch'),
    ]
    logger.info("Callbacks initialized (custom for AE training)")
    
    # ---- Dataset (reuse SOKE's H2SDataModule) ----
    datamodule = build_data(cfg)
    logger.info(f"Dataset initialized: {cfg.DATASET.H2S.DATASET_NAME}")
    
    # ---- Restore original stage ----
    cfg.TRAIN.STAGE = original_stage
    
    # ---- Model ----
    hot_cfg = cfg.HOT_QFORMER
    model = HoTQFormerLitModule(
        cfg=cfg,
        datamodule=datamodule,
        # Model params from config
        motion_dim=hot_cfg.MOTION_DIM,
        embed_dim=hot_cfg.EMBED_DIM,
        num_queries=hot_cfg.NUM_QUERIES,
        enc_depth=hot_cfg.ENC_DEPTH,
        qformer_depth=hot_cfg.QFORMER_DEPTH,
        dec_depth=hot_cfg.DEC_DEPTH,
        num_heads=hot_cfg.ENC_NUM_HEADS,
        max_seq_len=hot_cfg.MAX_SEQ_LEN,
        mlp_ratio=hot_cfg.MLP_RATIO,
        drop_rate=hot_cfg.DROP_RATE,
        attn_drop_rate=hot_cfg.ATTN_DROP_RATE,
        drop_path_rate=hot_cfg.DROP_PATH_RATE,
        # Loss params from config
        lambda_rec=cfg.LOSS.LAMBDA_REC,
        lambda_vel=cfg.LOSS.LAMBDA_VELOCITY,
        lambda_latent=cfg.LOSS.get('LAMBDA_LATENT', 0.0),
        recons_loss=cfg.LOSS.ABLATION.RECONS_LOSS,
        # Optimizer params from config
        lr=cfg.TRAIN.OPTIM.params.lr,
        betas=list(cfg.TRAIN.OPTIM.params.betas),
        weight_decay=cfg.TRAIN.OPTIM.params.weight_decay,
        lr_min=cfg.TRAIN.LR_SCHEDULER.params.eta_min,
    )
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"HoT-QFormer AE loaded: {n_params:,} trainable params ({n_params/1e6:.1f}M)")
    logger.info(f"  Bottleneck: {hot_cfg.NUM_QUERIES} queries × {hot_cfg.EMBED_DIM} dim")
    logger.info(f"  Encoder: {hot_cfg.ENC_DEPTH} blocks, Q-Former: {hot_cfg.QFORMER_DEPTH} layers")
    logger.info(f"  Decoder: {hot_cfg.DEC_DEPTH} blocks + TRA")
    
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
        strategy="ddp_find_unused_parameters_true" if len(cfg.DEVICE) > 1 else 'auto',
        benchmark=False,
        deterministic=False,
    )
    logger.info("Trainer initialized")
    
    # ---- Train ----
    if cfg.TRAIN.RESUME:
        trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.TRAIN.RESUME)
    else:
        trainer.fit(model, datamodule=datamodule)
    
    logger.info(f"Training complete. Outputs: {cfg.FOLDER_EXP}")


if __name__ == "__main__":
    main()