"""
Training script for mBart Seq2Seq Latent Generator (Phase 2).

Usage:
    CUDA_VISIBLE_DEVICES=1 python train_seq2seq.py --cfg configs/generator_seq2seq.yaml
"""

import os
import sys
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from torch.utils.data import DataLoader

from mGPT.config import parse_args, instantiate_from_config
from mGPT.data.build_data import build_data
from mGPT.data.utils import humanml3d_collate
from mGPT.utils.logger import create_logger

from sign_generator_seq2seq import Seq2SeqGeneratorLit
from sign_language_generator import TextMotionDataset


def main():
    # ---- Set GPU early ----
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
            filename='seq2seq-epoch{epoch:03d}-val_loss{val/loss:.4f}',
            monitor='val/loss', mode='min', save_top_k=3,
            save_last=True, auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval='epoch'),
    ]
    
    # ---- DataModule (for metadata) ----
    cfg.TRAIN.STAGE = "vae"
    datamodule = build_data(cfg)
    logger.info(f"DataModule: {cfg.DATASET.H2S.DATASET_NAME}")
    
    # ---- TextMotionDataset ----
    from mGPT.data.humanml.dataset_t2m_token import Text2MotionDatasetToken
    hparams = datamodule.hparams
    
    def make_dataset(split):
        base = Text2MotionDatasetToken(
            data_root=hparams.data_root, split=split,
            mean=hparams.mean, std=hparams.std,
            max_motion_length=hparams.max_motion_length,
            min_motion_length=hparams.min_motion_length,
            dataset_name=hparams.dataset_name,
            unit_length=hparams.unit_length,
            csl_root=hparams.csl_root,
            phoenix_root=hparams.get('phoenix_root', None),
        )
        return TextMotionDataset(base)
    
    train_dataset = make_dataset('train')
    val_dataset = make_dataset('val')
    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True,
        num_workers=cfg.TRAIN.NUM_WORKERS, collate_fn=humanml3d_collate,
        drop_last=True, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.EVAL.BATCH_SIZE, shuffle=False,
        num_workers=cfg.TRAIN.NUM_WORKERS, collate_fn=humanml3d_collate,
        pin_memory=True,
    )
    
    # ---- Model ----
    model = Seq2SeqGeneratorLit(cfg=cfg, datamodule=datamodule)
    
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable: {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.1f}%)")
    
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
    
    if cfg.TRAIN.RESUME:
        trainer.fit(model, train_dataloaders=train_loader,
                    val_dataloaders=val_loader, ckpt_path=cfg.TRAIN.RESUME)
    else:
        trainer.fit(model, train_dataloaders=train_loader,
                    val_dataloaders=val_loader)
    
    logger.info(f"Training complete. Outputs: {cfg.FOLDER_EXP}")


if __name__ == "__main__":
    main()
