"""
Precompute mBart text features for all samples.

Saves a dict: {sample_name: (S, 1024) tensor} as a .pt file.
Training then uses PrecomputedTextEncoder — no mBart needed at all.

Usage:
    python precompute_text_features_cl.py \
        --mbart_path deps/mbart-h2s-csl-phoenix \
        --output data/text_features_mbart.pt \
        --gpu 0
"""

import os
import sys
import argparse
import torch
from tqdm import tqdm
from transformers import MBartModel, MBartTokenizer

# Compatibility
_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, 'weights_only': kw.get('weights_only', False)})
torch.backends.cudnn.enabled = False


SRC_TO_LANG = {'how2sign': 'en_XX', 'csl': 'zh_CN', 'phoenix': 'de_DE'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mbart_path', type=str, default='deps/mbart-h2s-csl-phoenix')
    parser.add_argument('--output', type=str, default='data/text_features_mbart.pt')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--max_text_len', type=int, default=128)
    parser.add_argument('--fp16', action='store_true', help='Save as float16 to halve storage')
    args = parser.parse_args()
    
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ---- Load mBart ----
    print(f"[1/3] Loading mBart from {args.mbart_path}")
    mbart = MBartModel.from_pretrained(args.mbart_path)
    tokenizer = MBartTokenizer.from_pretrained(args.mbart_path, legacy=True)
    if len(tokenizer) > mbart.config.vocab_size:
        mbart.resize_token_embeddings(len(tokenizer))
    mbart.eval().to(device)
    encoder = mbart.get_encoder()
    print(f"  vocab_size={mbart.config.vocab_size}, d_model={mbart.config.d_model}")
    
    # ---- Load datasets ----
    print(f"[2/3] Loading datasets...")
    from omegaconf import OmegaConf
    from mGPT.data.humanml.dataset_m_vq_sign import H2SMotionDatasetVQ
    
    cfg_path = 'configs/hot_qformer_ae_cl.yaml'
    if os.path.exists(cfg_path):
        cfg = OmegaConf.load(cfg_path)
    else:
        cfg = OmegaConf.load('configs/hot_qformer_ae.yaml')
    
    h2s_cfg = cfg.DATASET.H2S
    mean = torch.load(h2s_cfg.MEAN_PATH)
    std = torch.load(h2s_cfg.STD_PATH)
    mean = mean[(3+3*11):]
    mean = torch.cat([mean[:-20], mean[-10:]], dim=0)
    std = std[(3+3*11):]
    std = torch.cat([std[:-20], std[-10:]], dim=0)
    
    all_features = {}
    
    for split in ['train', 'val', 'test']:
        print(f"\n  Processing {split}...")
        try:
            ds = H2SMotionDatasetVQ(
                data_root=h2s_cfg.ROOT,
                split=split,
                mean=mean, std=std,
                max_motion_length=h2s_cfg.MAX_MOTION_LEN,
                min_motion_length=h2s_cfg.MIN_MOTION_LEN,
                win_size=64,
                dataset_name=h2s_cfg.DATASET_NAME,
                unit_length=h2s_cfg.UNIT_LEN,
                csl_root=h2s_cfg.CSL_ROOT,
                phoenix_root=h2s_cfg.get('PHOENIX_ROOT', None),
            )
        except Exception as e:
            print(f"    Skip {split}: {e}")
            continue
        
        count = 0
        for idx in tqdm(range(len(ds)), desc=f"  {split}"):
            item = ds[idx]
            text = item[0]      # caption
            name = item[3]      # sample name
            src = item[9]       # dataset source
            
            if text is None or name is None:
                continue
            if name in all_features:
                continue  # already processed
            
            lang = SRC_TO_LANG.get(src, 'en_XX')
            tokenizer.src_lang = lang
            
            with torch.no_grad():
                encoded = tokenizer(
                    text,
                    truncation=True,
                    max_length=args.max_text_len,
                    return_tensors='pt',
                )
                input_ids = encoded['input_ids'].to(device)
                attention_mask = encoded['attention_mask'].to(device)
                
                out = encoder(input_ids=input_ids, attention_mask=attention_mask)
                feat = out.last_hidden_state[0].cpu()  # (S, 1024)
                
                if args.fp16:
                    feat = feat.half()
                
                all_features[name] = feat
            count += 1
        
        print(f"    {count} new samples encoded ({len(all_features)} total)")
    
    # ---- Save ----
    print(f"\n[3/3] Saving {len(all_features)} features to {args.output}")
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    torch.save(all_features, args.output)
    
    # Stats
    sizes = [v.shape[0] for v in all_features.values()]
    total_mb = sum(v.numel() * (2 if args.fp16 else 4) for v in all_features.values()) / 1e6
    print(f"  Seq lengths: min={min(sizes)}, max={max(sizes)}, mean={sum(sizes)/len(sizes):.0f}")
    print(f"  File size: ~{total_mb:.0f} MB")
    print("Done!")


if __name__ == '__main__':
    main()
