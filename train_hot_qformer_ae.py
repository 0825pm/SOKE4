"""Train HoT-QFormer AE.  Usage: python train_hot_qformer_ae.py --cfg configs/hot_qformer_ae.yaml"""
import os, sys, torch
_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
torch.set_float32_matmul_precision('medium')
for i, a in enumerate(sys.argv):
    if a == '--cfg' and i+1 < len(sys.argv):
        from omegaconf import OmegaConf; _t = OmegaConf.load(sys.argv[i+1])
        if hasattr(_t, 'USE_GPUS'): os.environ['CUDA_VISIBLE_DEVICES'] = str(_t.USE_GPUS)
        break

import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from mGPT.config import parse_args, instantiate_from_config
from mGPT.data.build_data import build_data
from mGPT.utils.logger import create_logger
from lightning_module_ae import HoTQFormerLitModule

def resolve_resume(cfg):
    ckpt_path = None
    if cfg.TRAIN.RESUME and os.path.isdir(cfg.TRAIN.RESUME):
        d = cfg.TRAIN.RESUME
        last = os.path.join(d, 'checkpoints', 'last.ckpt')
        if os.path.exists(last): ckpt_path = last; print(f"[Resume] ckpt: {last}")
        wb = os.path.join(d, 'wandb', 'latest-run')
        if os.path.isdir(wb):
            try:
                rf = [f for f in os.listdir(wb) if f.startswith('run-') and f.endswith('.wandb')]
                if rf: cfg.LOGGER.WANDB.params.id = rf[0].replace('run-','').replace('.wandb',''); print(f"[Resume] wandb: {cfg.LOGGER.WANDB.params.id}")
            except: pass
    elif cfg.TRAIN.PRETRAINED and os.path.exists(cfg.TRAIN.PRETRAINED):
        ckpt_path = cfg.TRAIN.PRETRAINED
    return ckpt_path

def main():
    cfg = parse_args(phase="train")
    orig_stage = cfg.TRAIN.STAGE; cfg.TRAIN.STAGE = "vae"
    logger = create_logger(cfg, phase="train"); logger.info(OmegaConf.to_yaml(cfg))
    pl.seed_everything(cfg.SEED_VALUE); os.environ["TOKENIZERS_PARALLELISM"] = "false"
    ckpt_path = resolve_resume(cfg)
    pl_loggers = []
    for ln in cfg.LOGGER.TYPE:
        if ln == 'wandb' and cfg.LOGGER.WANDB.params.project:
            pl_loggers.append(instantiate_from_config(eval(f'cfg.LOGGER.{ln.upper()}')))
    callbacks = [
        ModelCheckpoint(dirpath=os.path.join(cfg.FOLDER_EXP, 'checkpoints'),
            filename='ae-epoch{epoch:03d}-val{val/loss:.4f}', monitor='val/loss',
            mode='min', save_top_k=3, save_last=True, auto_insert_metric_name=False),
        LearningRateMonitor(logging_interval='epoch')]
    dm = build_data(cfg); cfg.TRAIN.STAGE = orig_stage
    h = cfg.HOT_QFORMER
    model = HoTQFormerLitModule(cfg=cfg, datamodule=dm,
        motion_dim=h.MOTION_DIM, embed_dim=h.EMBED_DIM, num_queries=h.NUM_QUERIES,
        enc_depth=h.ENC_DEPTH, qformer_depth=h.QFORMER_DEPTH, dec_depth=h.DEC_DEPTH,
        num_heads=h.ENC_NUM_HEADS, max_seq_len=h.MAX_SEQ_LEN,
        lambda_rec=h.get('LAMBDA_REC', 1.), lambda_vel=h.get('LAMBDA_VEL', 0.5),
        lr=cfg.TRAIN.OPTIM.params.lr, betas=tuple(cfg.TRAIN.OPTIM.params.betas),
        weight_decay=cfg.TRAIN.OPTIM.params.weight_decay, lr_min=cfg.TRAIN.LR_SCHEDULER.params.eta_min)
    precision = h.get('PRECISION', 'bf16-mixed')
    trainer = pl.Trainer(
        default_root_dir=cfg.FOLDER_EXP, max_epochs=cfg.TRAIN.END_EPOCH,
        accelerator=cfg.ACCELERATOR, devices=cfg.DEVICE, num_nodes=cfg.NUM_NODES,
        precision=precision, logger=pl_loggers, callbacks=callbacks,
        check_val_every_n_epoch=cfg.LOGGER.VAL_EVERY_STEPS,
        strategy='auto', benchmark=True, gradient_clip_val=1.0, log_every_n_steps=50)
    trainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)

if __name__ == '__main__': main()
