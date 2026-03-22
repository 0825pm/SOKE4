"""
Precompute GT latents and mBart encoder outputs for fast seq2seq training.

Eliminates two frozen forward passes per batch:
  1. AE encoder: motion (T, 133) → latent (32, 256)     — removed from training loop
  2. mBart encoder: text → hidden (S, 1024)              — removed from training loop

After precomputation, training only runs:
  cached_text_hidden → mBart decoder → regression head → cached_gt_latent
  
This reduces per-batch cost by ~70%.

Usage:
    CUDA_VISIBLE_DEVICES=1 python precompute_latents.py --cfg configs/generator_seq2seq.yaml --nodebug
"""

import os
import sys
import torch
import numpy as np
import pytorch_lightning as pl
from tqdm import tqdm
from pathlib import Path

from omegaconf import OmegaConf
from mGPT.config import parse_args
from mGPT.data.build_data import build_data
from mGPT.data.humanml.dataset_t2m_token import Text2MotionDatasetToken
from mGPT.data.utils import humanml3d_collate
from torch.utils.data import DataLoader

from sign_language_generator import TextMotionDataset
from hot_qformer_ae import HoTQFormerAutoEncoder
from transformers import MBartModel, MBartTokenizer


def main():
    # ---- GPU ----
    for i, arg in enumerate(sys.argv):
        if arg == '--cfg' and i + 1 < len(sys.argv):
            _tmp = OmegaConf.load(sys.argv[i + 1])
            if hasattr(_tmp, 'USE_GPUS'):
                os.environ['CUDA_VISIBLE_DEVICES'] = str(_tmp.USE_GPUS)
            break
    
    cfg = parse_args(phase="train")
    cfg.TRAIN.STAGE = "vae"
    pl.seed_everything(cfg.SEED_VALUE)
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    hot_cfg = cfg.HOT_QFORMER
    gen_cfg = cfg.GENERATOR
    
    output_dir = os.path.join(cfg.DATASET.H2S.ROOT, 'precomputed_latents')
    os.makedirs(output_dir, exist_ok=True)
    
    # ---- Load AE ----
    print("[1/4] Loading AE...")
    ae = HoTQFormerAutoEncoder(
        motion_dim=hot_cfg.MOTION_DIM, embed_dim=hot_cfg.EMBED_DIM,
        num_queries=hot_cfg.NUM_QUERIES, enc_depth=hot_cfg.ENC_DEPTH,
        enc_num_heads=hot_cfg.ENC_NUM_HEADS, qformer_depth=hot_cfg.QFORMER_DEPTH,
        qformer_num_heads=hot_cfg.QFORMER_NUM_HEADS, dec_depth=hot_cfg.DEC_DEPTH,
        dec_num_heads=hot_cfg.DEC_NUM_HEADS, max_seq_len=hot_cfg.MAX_SEQ_LEN,
    )
    ckpt = torch.load(gen_cfg.AE_CHECKPOINT, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    ae_sd = {k.replace('autoencoder.', ''): v for k, v in sd.items() if k.startswith('autoencoder.')}
    ae.load_state_dict(ae_sd if ae_sd else sd, strict=False)
    ae.eval().to(device)
    print(f"  AE loaded from {gen_cfg.AE_CHECKPOINT}")
    
    # ---- Load mBart encoder ----
    print("[2/4] Loading mBart encoder...")
    mbart = MBartModel.from_pretrained(gen_cfg.MBART_PATH)
    tokenizer = MBartTokenizer.from_pretrained(gen_cfg.MBART_PATH, legacy=True)
    if len(tokenizer) > mbart.config.vocab_size:
        mbart.resize_token_embeddings(len(tokenizer))
    mbart.eval().to(device)
    encoder = mbart.get_encoder()
    
    SRC_TO_LANG = {'how2sign': 'en_XX', 'csl': 'zh_CN', 'phoenix': 'de_DE'}
    print(f"  mBart loaded from {gen_cfg.MBART_PATH}")
    
    # ---- Build datasets ----
    print("[3/4] Building datasets...")
    datamodule = build_data(cfg)
    hparams = datamodule.hparams
    
    for split in ['train', 'val', 'test']:
        print(f"\n{'='*60}")
        print(f"Processing {split}...")
        print(f"{'='*60}")
        
        try:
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
            dataset = TextMotionDataset(base)
        except Exception as e:
            print(f"  Skip {split}: {e}")
            continue
        
        loader = DataLoader(
            dataset, batch_size=1, shuffle=False,
            num_workers=8, collate_fn=humanml3d_collate,
        )
        
        split_dir = os.path.join(output_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        
        count = 0
        for batch in tqdm(loader, desc=split):
            motion = batch['motion'].to(device)
            lengths = batch['length']
            texts = batch.get('text', [None])
            srcs = batch.get('src', ['how2sign'])
            names = batch.get('name', [f'{count}'])
            
            text = texts[0]
            src = srcs[0]
            name = names[0] if isinstance(names[0], str) else str(count)
            length = lengths[0].item() if isinstance(lengths[0], torch.Tensor) else lengths[0]
            
            if text is None or length == 0:
                continue
            
            with torch.no_grad():
                # 1. AE encode → GT latent (1, 32, 256)
                gt_latent = ae.encode(motion[:, :length])
                
                # 2. mBart encode → text hidden (1, S, 1024)
                encoding = tokenizer(
                    [text], padding='longest', max_length=128, truncation=True,
                    return_attention_mask=True, add_special_tokens=True,
                    return_tensors="pt", return_length=True,
                )
                input_ids = encoding.input_ids.to(device)
                attention_mask = encoding.attention_mask.to(device)
                token_len = encoding.length.to(device)
                
                # Language token correction
                lang_code = SRC_TO_LANG.get(src, 'en_XX')
                lang_id = tokenizer.convert_tokens_to_ids(lang_code)
                input_ids[0, token_len[0] - 1] = lang_id
                
                encoder_output = encoder(input_ids=input_ids, attention_mask=attention_mask)
                text_hidden = encoder_output.last_hidden_state
            
            # Save — use src subfolder + index prefix for unique names
            src_dir = os.path.join(split_dir, src)
            os.makedirs(src_dir, exist_ok=True)
            safe_name = name.replace('/', '_').replace('\\', '_')
            save_path = os.path.join(src_dir, f'{count:06d}_{safe_name}.npz')
            
            np.savez_compressed(
                save_path,
                gt_latent=gt_latent[0].cpu().numpy(),           # (32, 256)
                text_hidden=text_hidden[0].cpu().numpy(),        # (S, 1024)
                text_mask=attention_mask[0].cpu().numpy(),        # (S,)
                length=np.array([length]),                        # scalar
                text=np.array([text]),                            # string
                src=np.array([src]),                              # string
            )
            count += 1
        
        print(f"  Saved {count} samples to {split_dir}")
    
    print(f"\nDone! Precomputed latents saved to: {output_dir}")
    print("Use CachedLatentDataset in training for ~3x speedup.")


if __name__ == "__main__":
    main()