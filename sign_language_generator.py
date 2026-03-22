"""
Text-to-Sign Language Generation with HoT-QFormer Latent Space

Phase A (freeze_ae=True):
    AE frozen → predictor만 학습
    Text → [mBart Encoder] → [LatentPredictor] → predicted latent (N, D)
    GT motion → [Frozen AE Encoder] → GT latent (N, D)
    Loss: L1(predicted, GT) in latent space

Phase B (freeze_ae=False):
    AE decoder unfreeze → end-to-end joint fine-tuning
    Text → [mBart Encoder] → [LatentPredictor] → (N, D) → [AE Decoder] → motion
    Loss: L1(predicted_motion, GT_motion) + latent_loss

Inference:
    Text → mBart → LatentPredictor → (N, D) → AE Decoder → TRA → (T, 133) sign motion

NOTE on dataloader:
    SOKE's existing datasets don't return (text + raw motion) together.
    - vae stage: raw motion, but batch['text'] = sample name (not caption)
    - lm_pretrain stage: text caption, but batch['motion'] = discrete tokens
    We include a TextMotionDataset wrapper that returns both.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
from transformers import MBartModel, MBartTokenizer

from hot_qformer_ae import (
    HoTQFormerAutoEncoder,
    CrossAttention,
    Mlp,
    Attention,
)


# =============================================================================
# Dataset: Text + Raw Motion (wraps SOKE's data loading)
# =============================================================================

from torch.utils.data import Dataset


class TextMotionDataset(Dataset):
    """Wraps SOKE dataset to return actual text caption instead of sample name.
    
    SOKE's datasets put sample name in position 0, but we need text caption there.
    The all_data list already has 'text' field in each sample dict.
    This wrapper calls the base __getitem__ and swaps position 0.
    
    Works with Text2MotionDatasetToken (1:1 idx mapping to all_data).
    """
    def __init__(self, base_dataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        result = list(self.base[idx])
        # Get actual text caption and name from metadata
        data_idx = idx % len(self.base.all_data)
        sample = self.base.all_data[data_idx]
        text = sample.get('text', result[0])
        name = sample.get('name', str(idx))
        result[0] = text          # position 0 → batch['text']: actual text caption
        result[3] = name          # position 3 → batch['name']: actual sample name
        result[5] = None          # position 5 → disable EvalFlag in humanml3d_collate
        result[7] = [text]        # position 7 → batch['all_captions']
        return tuple(result)


# =============================================================================
# Latent Predictor: Text embeddings → Motion Latent (N, D)
# =============================================================================

class LatentPredictorLayer(nn.Module):
    """Self-attention among queries + cross-attention to text features."""
    def __init__(self, dim, num_heads=8, mlp_ratio=4., drop=0., attn_drop=0.):
        super().__init__()
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = Attention(dim, num_heads=num_heads, qkv_bias=True,
                                   attn_drop=attn_drop, proj_drop=drop)
        
        self.norm_cross_q = nn.LayerNorm(dim)
        self.norm_cross_kv = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=True,
                                         attn_drop=attn_drop, proj_drop=drop)
        
        self.norm_ffn = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, queries, text_features):
        queries = queries + self.self_attn(self.norm_self(queries))
        q_norm = self.norm_cross_q(queries)
        kv_norm = self.norm_cross_kv(text_features)
        queries = queries + self.cross_attn(q_norm, kv_norm, kv_norm)
        queries = queries + self.mlp(self.norm_ffn(queries))
        return queries


class LatentPredictor(nn.Module):
    """Predicts (N, D) motion latent from text encoder output via cross-attention."""
    def __init__(self, num_queries=32, latent_dim=256, text_dim=1024,
                 depth=6, num_heads=8, mlp_ratio=4., drop=0., attn_drop=0.):
        super().__init__()
        self.num_queries = num_queries
        self.latent_dim = latent_dim
        
        # Project text features to latent dim
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        
        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, latent_dim))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        
        self.query_pos = nn.Parameter(torch.zeros(1, num_queries, latent_dim))
        nn.init.trunc_normal_(self.query_pos, std=0.02)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            LatentPredictorLayer(dim=latent_dim, num_heads=num_heads,
                                 mlp_ratio=mlp_ratio, drop=drop, attn_drop=attn_drop)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, text_features):
        """
        Args:
            text_features: (B, S, D_text) - mBart encoder output
        Returns:
            latent: (B, N, D) - predicted motion latent
        """
        B = text_features.shape[0]
        text_proj = self.text_proj(text_features)
        queries = self.query_tokens.expand(B, -1, -1) + self.query_pos.expand(B, -1, -1)
        
        for layer in self.layers:
            queries = layer(queries, text_proj)
        
        return self.norm(queries)


# =============================================================================
# Length Predictor
# =============================================================================

class LengthPredictor(nn.Module):
    """Predicts target motion length from text features (mean-pooled)."""
    def __init__(self, text_dim=1024, hidden_dim=256, max_length=400):
        super().__init__()
        self.max_length = max_length
        self.net = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
    
    def forward(self, text_features, text_mask=None):
        if text_mask is not None:
            mask_f = text_mask.unsqueeze(-1).float()
            pooled = (text_features * mask_f).sum(1) / (mask_f.sum(1) + 1e-8)
        else:
            pooled = text_features.mean(dim=1)
        lengths = self.net(pooled).squeeze(-1)
        return torch.clamp(lengths, min=10, max=self.max_length)


# =============================================================================
# Full Text-to-Sign Generation Model
# =============================================================================

class SignLanguageGenerator(nn.Module):
    def __init__(
        self,
        # AE config (must match Stage 1)
        ae_checkpoint: str = '',
        ae_motion_dim: int = 133,
        ae_embed_dim: int = 256,
        ae_num_queries: int = 32,
        ae_enc_depth: int = 4,
        ae_qformer_depth: int = 4,
        ae_dec_depth: int = 4,
        ae_num_heads: int = 8,
        ae_max_seq_len: int = 400,
        
        # mBart
        mbart_path: str = 'deps/mbart-h2s-csl-phoenix',
        freeze_mbart: bool = True,
        
        # Latent predictor
        predictor_depth: int = 6,
        predictor_num_heads: int = 8,
        
        # Training mode
        freeze_ae: bool = True,       # Phase A: True, Phase B: False
        freeze_ae_encoder: bool = True,  # Always freeze encoder (latent target)
        
        # Length predictor
        use_length_predictor: bool = False,
        
        # General
        drop_rate: float = 0.1,
    ):
        super().__init__()
        
        self.ae_embed_dim = ae_embed_dim
        self.ae_num_queries = ae_num_queries
        self.ae_max_seq_len = ae_max_seq_len
        self.freeze_ae = freeze_ae
        self.freeze_ae_encoder = freeze_ae_encoder
        self.use_length_predictor = use_length_predictor
        
        # ---- 1. HoT-QFormer AE ----
        self.autoencoder = HoTQFormerAutoEncoder(
            motion_dim=ae_motion_dim,
            embed_dim=ae_embed_dim,
            num_queries=ae_num_queries,
            enc_depth=ae_enc_depth,
            enc_num_heads=ae_num_heads,
            qformer_depth=ae_qformer_depth,
            qformer_num_heads=ae_num_heads,
            dec_depth=ae_dec_depth,
            dec_num_heads=ae_num_heads,
            max_seq_len=ae_max_seq_len,
        )
        if ae_checkpoint:
            self._load_ae(ae_checkpoint)
        self._apply_ae_freeze()
        
        # ---- 2. mBart text encoder ----
        self.mbart = MBartModel.from_pretrained(mbart_path)
        self.tokenizer = MBartTokenizer.from_pretrained(mbart_path, legacy=True)
        
        # Resize embeddings to match tokenizer (SOKE adds custom tokens: en_ASL, zh_CSL, de_DGS etc.)
        if len(self.tokenizer) > self.mbart.config.vocab_size:
            self.mbart.resize_token_embeddings(len(self.tokenizer))
            print(f"[mBart] Resized embeddings: {self.mbart.config.vocab_size} → {len(self.tokenizer)}")
        
        self.mbart_dim = self.mbart.config.d_model  # 1024
        
        if freeze_mbart:
            for p in self.mbart.parameters():
                p.requires_grad = False
            print("[mBart] Frozen")
        
        # ---- 3. Latent Predictor (always trainable) ----
        self.latent_predictor = LatentPredictor(
            num_queries=ae_num_queries,
            latent_dim=ae_embed_dim,
            text_dim=self.mbart_dim,
            depth=predictor_depth,
            num_heads=predictor_num_heads,
            drop=drop_rate,
        )
        
        # ---- 4. Length Predictor (optional) ----
        if use_length_predictor:
            self.length_predictor = LengthPredictor(
                text_dim=self.mbart_dim,
                max_length=ae_max_seq_len,
            )

    # ---- AE loading and freezing ----
    
    def _load_ae(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            print(f"[AE] WARNING: checkpoint not found at {checkpoint_path}")
            return
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        state_dict = ckpt.get('state_dict', ckpt)
        ae_state = {}
        for k, v in state_dict.items():
            if k.startswith('autoencoder.'):
                ae_state[k.replace('autoencoder.', '')] = v
        if ae_state:
            self.autoencoder.load_state_dict(ae_state)
        else:
            self.autoencoder.load_state_dict(state_dict, strict=False)
        print(f"[AE] Loaded from {checkpoint_path}")

    def _apply_ae_freeze(self):
        """
        Phase A (freeze_ae=True):  전체 AE frozen
        Phase B (freeze_ae=False): AE encoder frozen, decoder trainable
        """
        if self.freeze_ae:
            # Phase A: 전체 freeze
            self.autoencoder.eval()
            for p in self.autoencoder.parameters():
                p.requires_grad = False
            print("[AE] Fully frozen (Phase A)")
        else:
            # Phase B: encoder always frozen (GT latent 추출용), decoder unfreeze
            # Encoder 부분 freeze
            for module in [self.autoencoder.enc_proj,
                           self.autoencoder.encoder_transformer,
                           self.autoencoder.qformer,
                           self.autoencoder.latent_norm]:
                module.eval()
                for p in module.parameters():
                    p.requires_grad = False
            
            # Decoder 부분 unfreeze
            for module in [self.autoencoder.decoder_transformer,
                           self.autoencoder.tra,
                           self.autoencoder.post_tra_transformer,
                           self.autoencoder.dec_proj]:
                for p in module.parameters():
                    p.requires_grad = True
            
            print("[AE] Encoder frozen, Decoder trainable (Phase B)")

    # ---- Text encoding ----
    
    # Language token mapping (same as SOKE's correct_lang_token)
    SRC_TO_LANG = {'how2sign': 'en_XX', 'csl': 'zh_CN', 'phoenix': 'de_DE'}
    
    def encode_text(self, texts: List[str], src: List[str] = None):
        """
        Encode text using mBart encoder with proper language tokens.
        
        mBart requires correct language tokens for multilingual:
          how2sign (English) → en_XX
          csl (Chinese)      → zh_CN
          phoenix (German)   → de_DE
        
        Args:
            texts: list of input strings
            src:   list of dataset source names (for language token)
        Returns:
            text_features: (B, S, 1024) - mBart encoder hidden states
            text_mask:     (B, S)
        """
        encoding = self.tokenizer(
            texts,
            padding='longest',
            max_length=128,
            truncation=True,
            return_attention_mask=True,
            add_special_tokens=True,
            return_tensors="pt",
            return_length=True,
        )
        
        device = next(self.mbart.parameters()).device
        input_ids = encoding.input_ids.to(device)
        attention_mask = encoding.attention_mask.to(device)
        token_len = encoding.length.to(device)
        
        # Correct language tokens based on dataset source (same as SOKE)
        if src is not None:
            B = input_ids.shape[0]
            for i in range(B):
                lang_code = self.SRC_TO_LANG.get(src[i], 'en_XX')
                lang_id = self.tokenizer.convert_tokens_to_ids(lang_code)
                # mBart puts language token at the end of the sequence
                last_pos = token_len[i] - 1
                input_ids[i, last_pos] = lang_id
        
        # Use only the encoder part of mBart
        encoder = self.mbart.get_encoder()
        
        if self.freeze_ae:
            with torch.no_grad():
                encoder_output = encoder(input_ids=input_ids,
                                         attention_mask=attention_mask)
            text_features = encoder_output.last_hidden_state.detach()
        else:
            encoder_output = encoder(input_ids=input_ids,
                                     attention_mask=attention_mask)
            text_features = encoder_output.last_hidden_state
        
        return text_features, attention_mask

    # ---- GT latent extraction ----
    
    @torch.no_grad()
    def encode_motion(self, motion, lengths=None):
        """Encode GT motion to latent using frozen AE encoder.
        Always no_grad — encoder is always frozen."""
        return self.autoencoder.encode(motion, lengths)

    # ---- Decode latent to motion ----
    
    def decode_latent(self, latent, target_length):
        """Decode latent to motion using AE decoder.
        Phase A: no_grad (frozen). Phase B: with grad (trainable)."""
        if self.freeze_ae:
            with torch.no_grad():
                return self.autoencoder.decode(latent, target_length)
        else:
            return self.autoencoder.decode(latent, target_length)

    # ---- Forward ----
    
    def forward(self, texts: List[str], motion: torch.Tensor,
                lengths: List[int], src: List[str] = None):
        """
        Training forward pass.
        
        Args:
            texts:   list[str] - input text captions
            motion:  (B, T, 133) - GT motion (padded)
            lengths: list[int] - actual motion lengths
            src:     list[str] - dataset source names
        Returns:
            dict with losses and predictions
        """
        B = motion.shape[0]
        T = motion.shape[1]
        
        # 1. Encode GT motion → latent target (always frozen)
        gt_latent = self.encode_motion(motion, lengths)  # (B, N, D)
        
        # 2. Encode text (with language tokens)
        text_features, text_mask = self.encode_text(texts, src=src)  # (B, S, 1024)
        
        # 3. Predict latent from text
        pred_latent = self.latent_predictor(text_features)  # (B, N, D)
        
        # 4. Compute losses
        losses = {}
        
        # Latent prediction loss (core loss for both phases)
        losses['loss_latent'] = F.smooth_l1_loss(pred_latent, gt_latent)
        
        # Phase B: also compute motion reconstruction loss
        if not self.freeze_ae:
            pred_motion = self.decode_latent(pred_latent, T)  # (B, T, 133)
            
            # Motion reconstruction loss with masking
            mask = torch.arange(T, device=motion.device).unsqueeze(0).expand(B, -1)
            mask = mask < torch.tensor(lengths, device=motion.device).unsqueeze(1)
            mask = mask.unsqueeze(-1)  # (B, T, 1)
            
            rec_loss = F.smooth_l1_loss(pred_motion * mask, motion * mask)
            losses['loss_motion'] = rec_loss
            
            # Velocity loss
            pred_vel = pred_motion[:, 1:] - pred_motion[:, :-1]
            gt_vel = motion[:, 1:] - motion[:, :-1]
            vel_mask = mask[:, 1:] & mask[:, :-1]
            vel_loss = F.smooth_l1_loss(pred_vel * vel_mask, gt_vel * vel_mask)
            losses['loss_vel'] = vel_loss
        
        # Length prediction loss (optional)
        if self.use_length_predictor:
            pred_lengths = self.length_predictor(text_features, text_mask)
            gt_lengths = torch.tensor(lengths, dtype=torch.float, device=motion.device)
            losses['loss_length'] = F.smooth_l1_loss(pred_lengths, gt_lengths)
        
        # Total loss
        if self.freeze_ae:
            # Phase A: only latent loss
            losses['loss'] = losses['loss_latent']
        else:
            # Phase B: weighted combination
            losses['loss'] = (losses['loss_latent'] 
                              + 1.0 * losses['loss_motion'] 
                              + 0.5 * losses.get('loss_vel', 0.0)
                              + 0.1 * losses.get('loss_length', 0.0))
        
        return losses

    # ---- Generation (inference) ----
    
    @torch.no_grad()
    def generate(self, texts: List[str], target_lengths: Optional[List[int]] = None,
                 src: Optional[List[str]] = None):
        """
        Generate sign motion from text.
        
        Args:
            texts:          list[str] - input text captions
            target_lengths: list[int] or None - if None, uses length predictor or default
            src:            list[str] or None - dataset source for language tokens
        Returns:
            motions: list of (T_i, 133) tensors - generated motions per sample
        """
        self.eval()
        
        # 1. Encode text (with language tokens)
        text_features, text_mask = self.encode_text(texts, src=src)
        
        # 2. Predict latent
        pred_latent = self.latent_predictor(text_features)  # (B, N, D)
        
        # 3. Determine lengths
        if target_lengths is None:
            if self.use_length_predictor:
                pred_len = self.length_predictor(text_features, text_mask)
                target_lengths = pred_len.round().long().tolist()
            else:
                # Default: 100 frames (5 seconds at 20fps)
                target_lengths = [100] * len(texts)
        
        # 4. Decode each sample (different lengths)
        motions = []
        for i, length in enumerate(target_lengths):
            length = min(length, self.ae_max_seq_len)
            motion = self.autoencoder.decode(pred_latent[i:i+1], length)  # (1, T, 133)
            motions.append(motion[0])  # (T, 133)
        
        return motions, pred_latent


# =============================================================================
# Lightning Module
# =============================================================================

import pytorch_lightning as pl


class SignLanguageGeneratorLit(pl.LightningModule):
    """Lightning wrapper for text-to-sign generation training."""
    
    def __init__(self, cfg, datamodule, **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=['datamodule', 'cfg'])
        self.cfg = cfg
        self.datamodule = datamodule
        
        gen_cfg = cfg.GENERATOR
        hot_cfg = cfg.HOT_QFORMER
        
        self.model = SignLanguageGenerator(
            ae_checkpoint=gen_cfg.AE_CHECKPOINT,
            ae_motion_dim=hot_cfg.MOTION_DIM,
            ae_embed_dim=hot_cfg.EMBED_DIM,
            ae_num_queries=hot_cfg.NUM_QUERIES,
            ae_enc_depth=hot_cfg.ENC_DEPTH,
            ae_qformer_depth=hot_cfg.QFORMER_DEPTH,
            ae_dec_depth=hot_cfg.DEC_DEPTH,
            ae_num_heads=hot_cfg.ENC_NUM_HEADS,
            ae_max_seq_len=hot_cfg.MAX_SEQ_LEN,
            mbart_path=gen_cfg.MBART_PATH,
            freeze_mbart=gen_cfg.FREEZE_MBART,
            predictor_depth=gen_cfg.PREDICTOR_DEPTH,
            predictor_num_heads=gen_cfg.PREDICTOR_NUM_HEADS,
            freeze_ae=gen_cfg.FREEZE_AE,
            freeze_ae_encoder=gen_cfg.get('FREEZE_AE_ENCODER', True),
            use_length_predictor=gen_cfg.get('USE_LENGTH_PREDICTOR', False),
            drop_rate=gen_cfg.get('DROP_RATE', 0.1),
        )
        
        self.feats2joints = datamodule.feats2joints

    def forward(self, batch):
        return self.model(
            texts=batch['text'],
            motion=batch['motion'],
            lengths=batch['length'],
            src=batch.get('src', None),
        )

    def _shared_step(self, batch, stage='train'):
        losses = self.model(
            texts=batch['text'],
            motion=batch['motion'],
            lengths=batch['length'],
            src=batch.get('src', None),
        )
        
        for k, v in losses.items():
            if isinstance(v, torch.Tensor):
                self.log(f'{stage}/{k}', v, prog_bar=(k == 'loss'),
                         batch_size=batch['motion'].shape[0], sync_dist=True)
        
        return losses['loss']

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, 'val')

    def configure_optimizers(self):
        # Only optimize trainable parameters
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in self.model.parameters())
        print(f"[Optimizer] Trainable: {n_trainable:,} / {n_total:,} "
              f"({100*n_trainable/n_total:.1f}%)")
        
        optimizer = torch.optim.AdamW(
            trainable,
            lr=self.cfg.TRAIN.OPTIM.params.lr,
            betas=list(self.cfg.TRAIN.OPTIM.params.betas),
            weight_decay=self.cfg.TRAIN.OPTIM.params.weight_decay,
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg.TRAIN.END_EPOCH,
            eta_min=self.cfg.TRAIN.LR_SCHEDULER.params.eta_min,
        )
        
        return {'optimizer': optimizer,
                'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}


# =============================================================================
# Quick test
# =============================================================================

if __name__ == '__main__':
    print("=== SignLanguageGenerator Architecture Test ===\n")
    
    # Simulate without real mBart (just test shapes)
    from hot_qformer_ae import HoTQFormerAutoEncoder
    
    # Test LatentPredictor standalone
    predictor = LatentPredictor(
        num_queries=32, latent_dim=256, text_dim=1024, depth=6, num_heads=8,
    )
    
    fake_text_features = torch.randn(2, 20, 1024)  # (B=2, S=20, D_text=1024)
    pred_latent = predictor(fake_text_features)
    print(f"LatentPredictor: text (2, 20, 1024) → latent {pred_latent.shape}")
    
    # Test LengthPredictor
    len_pred = LengthPredictor(text_dim=1024, max_length=400)
    pred_lengths = len_pred(fake_text_features)
    print(f"LengthPredictor: text (2, 20, 1024) → lengths {pred_lengths.shape}")
    
    # Parameter counts
    n_predictor = sum(p.numel() for p in predictor.parameters())
    n_len = sum(p.numel() for p in len_pred.parameters())
    print(f"\nParams — LatentPredictor: {n_predictor:,} ({n_predictor/1e6:.1f}M)")
    print(f"Params — LengthPredictor: {n_len:,} ({n_len/1e6:.2f}M)")
    
    # Test AE encode/decode roundtrip
    ae = HoTQFormerAutoEncoder(motion_dim=133, embed_dim=256, num_queries=32)
    motion = torch.randn(2, 80, 133)
    latent = ae.encode(motion)
    recon = ae.decode(latent, 80)
    print(f"\nAE roundtrip: motion (2, 80, 133) → latent {latent.shape} → recon {recon.shape}")
    
    # Full forward simulation (without mBart)
    print(f"\n--- Full pipeline shape check ---")
    print(f"Text → mBart encoder → (B, S, 1024)")
    print(f"(B, S, 1024) → LatentPredictor → (B, {pred_latent.shape[1]}, {pred_latent.shape[2]})")
    print(f"(B, N, D) → AE Decoder + TRA → (B, T, 133)")
    print(f"\nReady for training!")