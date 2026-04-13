"""
Training script for HoT-QFormer AE + Contrastive Learning.

Usage:
    python train_ae_cl.py --cfg configs/hot_qformer_ae_cl.yaml

Optional overrides:
    python train_ae_cl.py --cfg configs/hot_qformer_ae_cl.yaml \
        --batch_size 32 \
        --lambda_cl 0.5 \
        --freeze_ae_epochs 10 \
        --gpu 0
"""

import os
import sys
import argparse
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf

# ---- Compatibility patches ----
# PyTorch 2.6: weights_only=False
_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, 'weights_only': kw.get('weights_only', False)})

# cuDNN workaround
torch.backends.cudnn.enabled = False


def main():
    # ---- Parse args ----
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, required=True)
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lambda_cl', type=float, default=None)
    parser.add_argument('--freeze_ae_epochs', type=int, default=None)
    parser.add_argument('--ae_checkpoint', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    args, unknown = parser.parse_known_args()
    
    # ---- Load config ----
    cfg = OmegaConf.load(args.cfg)
    
    # Apply overrides
    if args.gpu is not None:
        cfg.USE_GPUS = str(args.gpu)
    if args.batch_size is not None:
        cfg.TRAIN.BATCH_SIZE = args.batch_size
    if args.lambda_cl is not None:
        cfg.LOSS.LAMBDA_CL = args.lambda_cl
    if args.freeze_ae_epochs is not None:
        cfg.FREEZE_AE_EPOCHS = args.freeze_ae_epochs
    if args.ae_checkpoint is not None:
        cfg.AE_CHECKPOINT = args.ae_checkpoint
    
    # Set GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg.USE_GPUS)
    
    # ---- SOKE imports (after GPU set) ----
    from mGPT.config import parse_args, instantiate_from_config
    from mGPT.data.build_data import build_data
    
    # ---- Seed ----
    pl.seed_everything(cfg.SEED_VALUE)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # ---- Dataset ----
    # Use SOKE's config system for datamodule
    soke_cfg = parse_args(phase="train")  # loads base SOKE config
    # Override with our settings
    soke_cfg.TRAIN.STAGE = "vae"  # H2SMotionDatasetVQ → returns text + motion
    soke_cfg.TRAIN.BATCH_SIZE = cfg.TRAIN.BATCH_SIZE
    soke_cfg.TRAIN.NUM_WORKERS = cfg.TRAIN.NUM_WORKERS
    for key in ['DATASET_NAME', 'ROOT', 'CSL_ROOT', 'PHOENIX_ROOT', 
                'MEAN_PATH', 'STD_PATH', 'MAX_MOTION_LEN', 'MIN_MOTION_LEN',
                'MAX_TEXT_LEN', 'PICK_ONE_TEXT', 'FRAME_RATE', 'UNIT_LEN', 'STD_TEXT']:
        if hasattr(cfg.DATASET.H2S, key):
            setattr(soke_cfg.DATASET.H2S, key, getattr(cfg.DATASET.H2S, key))
    
    datamodule = build_data(soke_cfg)
    print(f"[Data] {cfg.DATASET.H2S.DATASET_NAME}: "
          f"batch_size={cfg.TRAIN.BATCH_SIZE}, workers={cfg.TRAIN.NUM_WORKERS}")
    
    # ---- Model ----
    from lightning_module_cl import HoTQFormerCL_LitModule
    
    hot_cfg = cfg.HOT_QFORMER
    cl_cfg = cfg.CONTRASTIVE
    loss_cfg = cfg.LOSS
    
    model = HoTQFormerCL_LitModule(
        cfg=cfg,
        datamodule=datamodule,
        # AE params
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
        # Contrastive params
        text_dim=cl_cfg.TEXT_DIM,
        proj_dim=cl_cfg.PROJ_DIM,
        cl_temperature=cl_cfg.TEMPERATURE,
        mbart_path=cl_cfg.MBART_PATH,
        text_cache_path=cl_cfg.get('TEXT_CACHE_PATH', ''),
        # Loss params
        lambda_rec=loss_cfg.LAMBDA_REC,
        lambda_vel=loss_cfg.LAMBDA_VELOCITY,
        lambda_cl=loss_cfg.LAMBDA_CL,
        lambda_latent=loss_cfg.LAMBDA_LATENT,
        recons_loss=loss_cfg.ABLATION.RECONS_LOSS,
        # Warm start
        ae_checkpoint=cfg.get('AE_CHECKPOINT', ''),
        freeze_ae_epochs=cfg.get('FREEZE_AE_EPOCHS', 0),
        # CL warmup
        cl_warmup_epochs=cfg.get('CL_WARMUP_EPOCHS', 30),
        cl_lambda_start=cfg.get('CL_LAMBDA_START', 0.01),
        # Optimizer
        lr=cfg.TRAIN.OPTIM.params.lr,
        lr_proj=cfg.get('LR_PROJ', 1e-3),
        betas=tuple(cfg.TRAIN.OPTIM.params.betas),
        weight_decay=cfg.TRAIN.OPTIM.params.weight_decay,
        lr_min=cfg.TRAIN.LR_SCHEDULER.params.eta_min,
    )
    
    n_total = sum(p.numel() for p in model.model.parameters())
    n_train = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    print(f"[Model] Total: {n_total:,} ({n_total/1e6:.1f}M), "
          f"Trainable: {n_train:,} ({n_train/1e6:.1f}M)")
    
    # ---- Experiment dir ----
    exp_dir = os.path.join('experiments/mgpt', cfg.NAME)
    os.makedirs(exp_dir, exist_ok=True)
    
    # ---- Logger ----
    pl_loggers = []
    if 'wandb' in cfg.LOGGER.TYPE:
        from pytorch_lightning.loggers import WandbLogger
        pl_loggers.append(WandbLogger(
            project=cfg.LOGGER.WANDB.params.project,
            name=cfg.NAME,
            save_dir=exp_dir,
        ))
    
    # ---- Callbacks ----
    from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
    
    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(exp_dir, 'checkpoints'),
            filename='ae_cl-epoch{epoch:03d}-val_loss{val/loss:.4f}',
            monitor='val/loss',
            mode='min',
            save_top_k=3,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval='epoch'),
    ]
    
    # ---- Trainer ----
    trainer = pl.Trainer(
        accelerator=cfg.ACCELERATOR,
        devices=1,
        max_epochs=cfg.TRAIN.END_EPOCH,
        logger=pl_loggers if pl_loggers else None,
        callbacks=callbacks,
        default_root_dir=exp_dir,
        precision='bf16-mixed',
        gradient_clip_val=1.0,
        log_every_n_steps=50,
        val_check_interval=cfg.LOGGER.get('VAL_EVERY_STEPS', 10),
        check_val_every_n_epoch=cfg.LOGGER.get('VAL_EVERY_STEPS', 10),
    )
    
    # ---- Train ----
    print(f"\n{'='*60}")
    print(f"Starting training: {cfg.NAME}")
    print(f"  AE checkpoint: {cfg.get('AE_CHECKPOINT', 'None (from scratch)')}")
    print(f"  λ_rec={loss_cfg.LAMBDA_REC}, λ_vel={loss_cfg.LAMBDA_VELOCITY}, "
          f"λ_cl={loss_cfg.LAMBDA_CL}")
    print(f"  CL warmup: {cfg.get('CL_LAMBDA_START', 0.01)} → {loss_cfg.LAMBDA_CL} "
          f"over {cfg.get('CL_WARMUP_EPOCHS', 30)} epochs")
    print(f"{'='*60}\n")
    
    ckpt_path = args.resume or (cfg.TRAIN.RESUME if cfg.TRAIN.RESUME else None)
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()