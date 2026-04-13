"""
Train LG-Tok Tokenizer for Sign Language.

Adapts LG-Tok's Transformer-based tokenizer + ScaleVQ to sign language data:
  - Input: 133-dim SMPL-X (body 43 + lhand 45 + rhand 45)
  - Text encoder: mBart (multilingual: en/zh/de)
  - Data: How2Sign + CSL-Daily + Phoenix-2014T (~56K samples)

LG-Tok pipeline:
  Motion (T, 133) + Text → [Encoder with text cross-attn] → Latent tokens (N, D)
    → [ScaleVQ] → Discrete codes → [Decoder with text cross-attn] → Motion (T, 133)

Usage:
    cd ~/Projects/research/SOKE4
    python train_tok_sign.py --name lgtok-sign-v1 \
        --gpu_id 0 \
        --batch_size 64 \
        --dataset sign \
        --text_model mbart \
        --text_max_len 128 \
        --unit_length 8 \
        --num_latent_tokens 49

Key differences from original LG-Tok train_tok.py:
  1. input_width = 133 (not 263)
  2. Text model = mBart (not LLaMA) — frozen, 1024-dim output
  3. Dataset = SignMotionDataset wrapping SOKE's data
  4. Language tags in text strings for multilingual support
"""

import os
import sys
import torch
import numpy as np
from os.path import join as pjoin
from torch.utils.data import DataLoader, RandomSampler

# ============================================================
# Monkey-patch for PyTorch 2.6+ compatibility
# ============================================================
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

# ============================================================
# Add project root to path
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from options.tok_option import arg_parse
from models.tokenizer.tokenizer import Tokenizer
from trainers.vq_trainer import VQTokenizerTrainer

# Our sign language adaptations
from sign_dataset import SignMotionDataset
from mbart_text_wrapper import MBartTextWrapper


def build_sign_tokenizer(opt, input_width=133):
    """
    Build LG-Tok Tokenizer with mBart text encoder for sign language.
    
    Strategy:
      1. Temporarily set text_model to a known type to let Tokenizer.__init__ run
      2. Replace text_model with MBartTextWrapper
      3. Re-initialize text_embed projection to match mBart's 1024-dim
    """
    
    # --- Build tokenizer with dummy text model first ---
    # We need to handle the text model initialization specially
    # Save original text_model arg and override
    original_text_model = opt.text_model
    
    # Create the mBart wrapper
    mbart_path = getattr(opt, 'mbart_path', 'deps/mbart-h2s-csl-phoenix')
    mbart_wrapper = MBartTextWrapper(mbart_path, opt.text_max_len)
    mbart_dim = mbart_wrapper.embed_dim  # 1024
    
    # Now build the tokenizer
    # We'll need to temporarily monkey-patch TextEmbedding to return our mbart wrapper
    import models.tokenizer.text_wrapper as tw
    original_TextEmbedding = tw.TextEmbedding
    
    class MBartTextEmbeddingShim:
        """Shim that returns pre-built mBart wrapper."""
        def __init__(self, *args, **kwargs):
            pass
        
        def __new__(cls, *args, **kwargs):
            return mbart_wrapper
    
    tw.TextEmbedding = MBartTextEmbeddingShim
    
    try:
        net = Tokenizer(
            opt,
            num_latent_tokens=opt.num_latent_tokens,
            input_width=input_width,
            latent_dim=opt.latent_dim,
            depth=opt.depth,
            dropout=opt.dropout,
            ff_size=opt.ff_size,
            activation=opt.activation,
            patch_size=opt.patch_size,
            norm_first=opt.norm_first,
            norm=opt.norm,
            qk_norm=opt.qk_norm,
            pos_embed=opt.pos_embed,
            rope_base=opt.rope_base,
            enc_moiton_text_embed=opt.enc_moiton_text_embed,
            dec_latent_text_embed=opt.dec_latent_text_embed,
            cond_drop_prob=opt.cond_drop_prob,
            mae_motion_drop=opt.mae_motion_drop,
            mae_motion_drop_max=opt.mae_motion_drop_max,
            tfg=opt.tfg,
            mfg=getattr(opt, 'mfg', 0.0),
            code_dim=getattr(opt, 'code_dim', 512),
            text_model=opt.text_model,
            text_max_len=opt.text_max_len,
            quant_type=getattr(opt, 'quant_type', 'mosa'),
            max_motion_length=opt.max_motion_length,
        )
    finally:
        tw.TextEmbedding = original_TextEmbedding
    
    # Verify text model is mBart
    assert isinstance(net.text_model, MBartTextWrapper), \
        f"Text model should be MBartTextWrapper, got {type(net.text_model)}"
    
    print(f"[Tokenizer] text_model = MBartTextWrapper (dim={mbart_dim})")
    print(f"[Tokenizer] input_width = {input_width}")
    print(f"[Tokenizer] num_latent_tokens = {opt.num_latent_tokens}")
    print(f"[Tokenizer] latent_dim = {opt.latent_dim}")
    
    return net


def main():
    # ============================================================
    # Parse options (reuse LG-Tok's arg_parse with sign-specific defaults)
    # ============================================================
    opt = arg_parse(is_train=True)
    
    # Sign language specific overrides
    opt.joints_num = 133  # SMPL-X dim
    input_width = 133
    
    if not hasattr(opt, 'max_motion_length'):
        opt.max_motion_length = 400
    
    if opt.text_model == 'clip':
        print("[WARN] text_model='clip' detected, switching to 'mbart' for sign language")
        opt.text_model = 'mbart'
    
    # ============================================================
    # Device
    # ============================================================
    opt.device = torch.device(f'cuda:{opt.gpu_id}' if torch.cuda.is_available() else 'cpu')
    torch.cuda.set_device(opt.gpu_id)
    
    # ============================================================
    # Data paths (SOKE convention)
    # ============================================================
    data_root = getattr(opt, 'data_root', './data/How2Sign')
    csl_root = getattr(opt, 'csl_root', './data/CSL-Daily')
    phoenix_root = getattr(opt, 'phoenix_root', './data/Phoenix_2014T')
    
    # Mean/Std
    mean_path = pjoin(csl_root, 'mean.npy')
    std_path = pjoin(csl_root, 'std.npy')
    
    # Try .pt if .npy doesn't exist
    if not os.path.exists(mean_path):
        mean_path = pjoin(csl_root, 'mean.pt')
        std_path = pjoin(csl_root, 'std.pt')
    
    if os.path.exists(mean_path):
        if mean_path.endswith('.pt'):
            mean = torch.load(mean_path, weights_only=False)
            std = torch.load(std_path, weights_only=False)
            if isinstance(mean, torch.Tensor):
                mean = mean.numpy()
                std = std.numpy()
        else:
            mean = np.load(mean_path)
            std = np.load(std_path)
    else:
        print(f"[WARN] Mean/std not found at {mean_path}, using zeros/ones")
        mean = np.zeros(input_width)
        std = np.ones(input_width)
    
    opt.data_root = data_root
    
    # ============================================================
    # Build model
    # ============================================================
    net = build_sign_tokenizer(opt, input_width=input_width)
    
    pc = sum(p.numel() for p in net.parameters())
    pc_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f'[Model] Total: {pc/1e6:.2f}M, Trainable: {pc_train/1e6:.2f}M')
    
    # ============================================================
    # Build datasets
    # ============================================================
    dataset_name = 'how2sign_csl_phoenix'  # full multilingual
    
    train_dataset = SignMotionDataset(
        data_root=data_root,
        split='train',
        mean=mean,
        std=std,
        max_motion_length=opt.max_motion_length,
        min_motion_length=getattr(opt, 'min_motion_length', 40),
        unit_length=opt.unit_length,
        dataset_name=dataset_name,
        csl_root=csl_root,
        phoenix_root=phoenix_root,
    )
    
    val_dataset = SignMotionDataset(
        data_root=data_root,
        split='val',
        mean=mean,
        std=std,
        max_motion_length=opt.max_motion_length,
        min_motion_length=getattr(opt, 'min_motion_length', 40),
        unit_length=opt.unit_length,
        dataset_name=dataset_name,
        csl_root=csl_root,
        phoenix_root=phoenix_root,
    )
    
    # ============================================================
    # Build dataloaders
    # ============================================================
    train_loader = DataLoader(
        train_dataset,
        batch_size=opt.batch_size,
        drop_last=True,
        num_workers=8,
        pin_memory=True,
        shuffle=True,
        persistent_workers=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=opt.batch_size,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        shuffle=False,
    )
    
    print(f'[Data] Train: {len(train_dataset)}, Val: {len(val_dataset)}')
    print(f'[Data] Train batches: {len(train_loader)}, Val batches: {len(val_loader)}')
    
    # ============================================================
    # Build trainer and train
    # ============================================================
    trainer = VQTokenizerTrainer(opt, vq_model=net)
    
    # Note: LG-Tok's VQTokenizerTrainer.train expects:
    #   train_loader yielding (motion, m_length, text)
    #   val_loader yielding same
    #   eval_val_loader for FID evaluation (optional, can be None for sign)
    #   eval_wrapper for evaluation metrics (optional)
    
    # For sign language, we skip LG-Tok's evaluation (no sign FID evaluator)
    # Instead, just track reconstruction loss and codebook usage
    trainer.train(
        train_loader,
        train_loader_ood=None,  # No OOD split needed
        val_loader=val_loader,
        eval_val_loader=None,   # No FID evaluator for sign
        eval_wrapper=None,
        plot_eval=None,
    )
    
    print("[DONE] Training complete!")


if __name__ == "__main__":
    main()
