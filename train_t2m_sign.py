"""
Train SAR Generative Model for Sign Language.

Pipeline:
  1. Pretrained LG-Tok tokenizer encodes motion → discrete token indices
  2. SAR transformer learns: text → token sequence (autoregressive)
  3. At inference: text → SAR → tokens → LG-Tok decoder → sign motion

This script:
  - Loads pretrained LG-Tok sign tokenizer
  - Tokenizes all training motions → (token_indices, text) pairs
  - Trains SAR transformer with classifier-free guidance

Usage:
    cd ~/Projects/research/SOKE4
    python train_t2m_sign.py --vq_name lgtok-sign-v1 \
        --dataset sign \
        --name sar-sign-v1 \
        --gpu_id 0 \
        --batch_size 64 \
        --ff_size 768 \
        --milestones 100 200
"""

import os
import sys
import torch
import numpy as np
from os.path import join as pjoin
from torch.utils.data import DataLoader

# PyTorch 2.6+ compat
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from options.t2m_option import TrainT2MOptions
from models.tokenizer.tokenizer import Tokenizer
from models.t2m.mosa.transformer import Transformer
from models.t2m.mosa.trainer import TransformerTrainer

from sign_dataset import SignMotionDataset
from mbart_text_wrapper import MBartTextWrapper
from train_tok_sign import build_sign_tokenizer
from utils.get_opt import get_opt
from utils.tools import fixseed


class SignText2MotionDataset(torch.utils.data.Dataset):
    """
    Pre-tokenized sign motion dataset for SAR generation training.
    
    Loads pretrained LG-Tok tokenizer, encodes all motions to discrete tokens.
    Returns: (caption, tokens, m_length) for generation training.
    """
    
    def __init__(self, sign_dataset, tokenizer, device, max_token_length=49, tfg=1.0):
        """
        Args:
            sign_dataset: SignMotionDataset instance
            tokenizer: Pretrained LG-Tok Tokenizer
            device: torch device for tokenization
            max_token_length: num_latent_tokens from tokenizer
        """
        self.max_token_length = max_token_length
        self.data = []
        
        print(f"[Tokenizing] {len(sign_dataset)} samples...")
        tokenizer.eval()
        
        batch_size = 64
        loader = DataLoader(sign_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        with torch.no_grad():
            for motion, m_length, texts in loader:
                motion = motion.float().to(device)
                m_length_list = m_length.tolist()
                
                # Quantize: motion + text → discrete token indices
                code_indices = tokenizer.quantize(
                    motion, m_length_list, list(texts), tfg=tfg
                )
                # code_indices shape: (B, num_scales, num_latent_tokens) or (B, num_latent_tokens, num_scales)
                
                for i in range(len(texts)):
                    self.data.append({
                        'text': texts[i],
                        'tokens': code_indices[i].cpu(),
                        'm_length': m_length_list[i],
                    })
        
        print(f"[Tokenizing] Done. {len(self.data)} samples tokenized.")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, item):
        d = self.data[item]
        return d['tokens'], d['m_length'], d['text']


def main():
    parser = TrainT2MOptions()
    parser.initialize()
    opt = parser.parser.parse_args()
    
    fixseed(getattr(opt, 'seed', 2025))
    
    opt.device = torch.device(f'cuda:{opt.gpu_id}' if torch.cuda.is_available() else 'cpu')
    torch.cuda.set_device(opt.gpu_id)
    
    # ============================================================
    # Load pretrained tokenizer
    # ============================================================
    vq_opt_path = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.vq_name, 'opt.txt')
    vq_opt = get_opt(vq_opt_path, opt.device)
    
    # Build tokenizer (same as training)
    vq_model = build_sign_tokenizer(vq_opt, input_width=133)
    
    # Load pretrained weights
    ckpt_path = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.vq_name, 'best_fid.tar')
    if not os.path.exists(ckpt_path):
        ckpt_path = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.vq_name, 'latest.tar')
    
    ckpt = torch.load(ckpt_path)
    vq_model.load_state_dict(ckpt['vq_model'], strict=False)
    vq_model.eval().to(opt.device)
    print(f"[VQ] Loaded from {ckpt_path}")
    
    # ============================================================
    # Data
    # ============================================================
    data_root = getattr(vq_opt, 'data_root', './data/How2Sign')
    csl_root = getattr(vq_opt, 'csl_root', './data/CSL-Daily')
    phoenix_root = getattr(vq_opt, 'phoenix_root', './data/Phoenix_2014T')
    
    mean_path = pjoin(csl_root, 'mean.npy')
    std_path = pjoin(csl_root, 'std.npy')
    if not os.path.exists(mean_path):
        mean_path = pjoin(csl_root, 'mean.pt')
        std_path = pjoin(csl_root, 'std.pt')
    
    if mean_path.endswith('.pt'):
        mean = torch.load(mean_path).numpy() if isinstance(torch.load(mean_path), torch.Tensor) else np.array(torch.load(mean_path))
        std = torch.load(std_path).numpy() if isinstance(torch.load(std_path), torch.Tensor) else np.array(torch.load(std_path))
    else:
        mean = np.load(mean_path)
        std = np.load(std_path)
    
    sign_train = SignMotionDataset(
        data_root=data_root, split='train', mean=mean, std=std,
        max_motion_length=vq_opt.max_motion_length,
        unit_length=vq_opt.unit_length,
        dataset_name='how2sign_csl_phoenix',
        csl_root=csl_root, phoenix_root=phoenix_root,
    )
    sign_val = SignMotionDataset(
        data_root=data_root, split='val', mean=mean, std=std,
        max_motion_length=vq_opt.max_motion_length,
        unit_length=vq_opt.unit_length,
        dataset_name='how2sign_csl_phoenix',
        csl_root=csl_root, phoenix_root=phoenix_root,
    )
    
    # Pre-tokenize
    train_dataset = SignText2MotionDataset(sign_train, vq_model, opt.device)
    val_dataset = SignText2MotionDataset(sign_val, vq_model, opt.device)
    
    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size,
                              shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=opt.batch_size,
                            shuffle=False, drop_last=True, num_workers=4)
    
    # ============================================================
    # Build SAR generation model
    # ============================================================
    # LG-Tok uses MOSA/MoMask-style transformer for generation
    # The text encoder here is from the tokenizer (shared, or separate)
    
    t2m_transformer = Transformer(
        code_dim=vq_opt.latent_dim,
        vq_model=vq_model,
        cond_mode='text',
        cond_drop_prob=opt.cond_drop_prob,
        latent_dim=opt.ff_size,  # transformer hidden dim
        clip_dim=vq_model.text_model.embed_dim,  # mBart = 1024
        clip_version=None,  # We pass text features directly
        opt=opt,
    )
    
    pc = sum(p.numel() for p in t2m_transformer.parameters_wo_clip())
    print(f'[SAR] Trainable params: {pc/1e6:.2f}M')
    
    # ============================================================
    # Train
    # ============================================================
    trainer = TransformerTrainer(opt, t2m_transformer, vq_model)
    trainer.train(train_loader, val_loader, eval_val_loader=None, eval_wrapper=None, plot_eval=None)
    
    print("[DONE] Generation model training complete!")


if __name__ == "__main__":
    main()
