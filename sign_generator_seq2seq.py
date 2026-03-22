"""
Text-to-Sign Generation: mBart Seq2Seq + Regression Head

Phase 2 model that generates (32, 256) latent sequence from text using
mBart's pretrained encoder-decoder with a continuous regression head.

Architecture:
  Training (teacher forcing):
    Text → [mBart Encoder] → encoder hidden (S, 1024)
    GT latent (32, 256) → [proj 256→1024] → shift right → [mBart Decoder] → (32, 1024)
    (32, 1024) → [regression head 1024→256] → predicted latent (32, 256)
    Loss: L1(predicted, GT)

  Inference (autoregressive):
    Text → [mBart Encoder] → encoder hidden
    [BOS] → [mBart Decoder] → latent_1
    [BOS, latent_1] → [mBart Decoder] → latent_2
    ... (32 steps)
    (32, 256) → [Frozen AE Decoder + TRA] → sign motion (T, 133)

Key advantages over failed one-shot LatentPredictor:
  - Pretrained mBart encoder-decoder cross-attention (already aligned)
  - Sequential generation: 256-dim per step, not 8192-dim at once
  - Teacher forcing: stable training with GT context
  - Multilingual: mBart handles en/zh/de natively
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import List, Optional
from transformers import MBartForConditionalGeneration, MBartTokenizer

from hot_qformer_ae import HoTQFormerAutoEncoder


# =============================================================================
# LoRA Module
# =============================================================================

class LoRALinear(nn.Module):
    """LoRA adapter for nn.Linear. Freezes original weight, trains low-rank A/B."""
    def __init__(self, original: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05):
        super().__init__()
        self.original = original
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        
        # Freeze original
        self.original.weight.requires_grad = False
        if self.original.bias is not None:
            self.original.bias.requires_grad = False
        
        # Low-rank adapters
        self.lora_A = nn.Linear(original.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, original.out_features, bias=False)
        self.lora_dropout = nn.Dropout(dropout)
        
        # Init: A = kaiming, B = zero → starts as identity
        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x):
        original_out = self.original(x)
        lora_out = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return original_out + lora_out


def apply_lora_to_decoder(decoder, r=16, alpha=32, dropout=0.05):
    """Apply LoRA to all q_proj, k_proj, v_proj, out_proj in decoder layers."""
    count = 0
    for name, module in decoder.named_modules():
        if isinstance(module, nn.Linear) and any(
            t in name for t in ['q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2']
        ):
            # Navigate to parent and replace
            parts = name.split('.')
            parent = decoder
            for p in parts[:-1]:
                parent = getattr(parent, p)
            attr_name = parts[-1]
            original = getattr(parent, attr_name)
            setattr(parent, attr_name, LoRALinear(original, r=r, alpha=alpha, dropout=dropout))
            count += 1
    return count


# =============================================================================
# Seq2Seq Latent Generator
# =============================================================================

class Seq2SeqLatentGenerator(nn.Module):
    """
    mBart encoder-decoder that outputs continuous latent vectors instead of token logits.
    
    mBart decoder receives projected latent embeddings as inputs_embeds,
    cross-attends to text encoder, and outputs are mapped to latent space
    via a regression head.
    
    Supports LoRA: freeze decoder, train only low-rank adapters (~2M params).
    """
    def __init__(
        self,
        # AE config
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
        freeze_mbart_encoder: bool = True,
        freeze_mbart_decoder: bool = False,
        
        # LoRA
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        
        # AE freeze
        freeze_ae: bool = True,
        
        # General
        drop_rate: float = 0.1,
    ):
        super().__init__()
        
        self.ae_embed_dim = ae_embed_dim
        self.ae_num_queries = ae_num_queries
        self.ae_max_seq_len = ae_max_seq_len
        self.freeze_ae = freeze_ae
        
        # ---- 1. Frozen HoT-QFormer AE ----
        self.autoencoder = HoTQFormerAutoEncoder(
            motion_dim=ae_motion_dim, embed_dim=ae_embed_dim,
            num_queries=ae_num_queries, enc_depth=ae_enc_depth,
            enc_num_heads=ae_num_heads, qformer_depth=ae_qformer_depth,
            qformer_num_heads=ae_num_heads, dec_depth=ae_dec_depth,
            dec_num_heads=ae_num_heads, max_seq_len=ae_max_seq_len,
        )
        if ae_checkpoint:
            self._load_ae(ae_checkpoint)
        # AE encoder always frozen (GT latent extraction)
        self._freeze_ae_encoder()
        if freeze_ae:
            self._freeze_ae_decoder()
        
        # ---- 2. mBart ----
        self.mbart = MBartForConditionalGeneration.from_pretrained(mbart_path)
        self.tokenizer = MBartTokenizer.from_pretrained(mbart_path, legacy=True)
        
        # Resize embeddings for SOKE's custom tokens
        if len(self.tokenizer) > self.mbart.config.vocab_size:
            self.mbart.resize_token_embeddings(len(self.tokenizer))
            print(f"[mBart] Resized embeddings → {len(self.tokenizer)}")
        
        self.mbart_dim = self.mbart.config.d_model  # 1024
        
        # Always freeze encoder
        if freeze_mbart_encoder:
            for p in self.mbart.get_encoder().parameters():
                p.requires_grad = False
            print("[mBart Encoder] Frozen")
        
        # LoRA or full fine-tune for decoder
        if use_lora:
            # First freeze all decoder params
            for p in self.mbart.get_decoder().parameters():
                p.requires_grad = False
            # Then apply LoRA adapters (these are trainable)
            n_lora = apply_lora_to_decoder(
                self.mbart.get_decoder(), r=lora_r, alpha=lora_alpha, dropout=lora_dropout
            )
            lora_params = sum(p.numel() for p in self.mbart.get_decoder().parameters() if p.requires_grad)
            print(f"[mBart Decoder] LoRA applied: {n_lora} layers, {lora_params:,} trainable params "
                  f"(r={lora_r}, alpha={lora_alpha})")
        elif freeze_mbart_decoder:
            for p in self.mbart.get_decoder().parameters():
                p.requires_grad = False
            print("[mBart Decoder] Frozen")
        
        # ---- 3. Projection layers ----
        # Latent (256) → mBart decoder input (1024)
        self.latent_to_mbart = nn.Sequential(
            nn.Linear(ae_embed_dim, self.mbart_dim),
            nn.LayerNorm(self.mbart_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
        )
        
        # mBart decoder output (1024) → Latent (256)
        self.mbart_to_latent = nn.Sequential(
            nn.LayerNorm(self.mbart_dim),
            nn.Linear(self.mbart_dim, self.mbart_dim // 2),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(self.mbart_dim // 2, ae_embed_dim),
        )
        
        # Learned BOS embedding for decoder start
        self.bos_embed = nn.Parameter(torch.zeros(1, 1, self.mbart_dim))
        nn.init.trunc_normal_(self.bos_embed, std=0.02)
        
        # Position embeddings for the 32 latent positions
        self.latent_pos_embed = nn.Parameter(torch.zeros(1, ae_num_queries, self.mbart_dim))
        nn.init.trunc_normal_(self.latent_pos_embed, std=0.02)

    # ---- AE loading / freezing ----
    
    def _load_ae(self, path):
        if not os.path.exists(path):
            print(f"[AE] WARNING: not found at {path}")
            return
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        sd = ckpt.get('state_dict', ckpt)
        ae_sd = {k.replace('autoencoder.', ''): v for k, v in sd.items() if k.startswith('autoencoder.')}
        if ae_sd:
            self.autoencoder.load_state_dict(ae_sd)
        else:
            self.autoencoder.load_state_dict(sd, strict=False)
        print(f"[AE] Loaded from {path}")

    def _freeze_ae_encoder(self):
        for m in [self.autoencoder.enc_proj, self.autoencoder.encoder_transformer,
                  self.autoencoder.qformer, self.autoencoder.latent_norm]:
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
        print("[AE Encoder] Frozen")

    def _freeze_ae_decoder(self):
        for m in [self.autoencoder.decoder_transformer, self.autoencoder.tra,
                  self.autoencoder.post_tra_transformer, self.autoencoder.dec_proj]:
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
        print("[AE Decoder] Frozen")

    # ---- Language token mapping ----
    
    SRC_TO_LANG = {'how2sign': 'en_XX', 'csl': 'zh_CN', 'phoenix': 'de_DE'}

    # ---- Text encoding ----
    
    def encode_text(self, texts: List[str], src: List[str] = None):
        """Encode text with mBart encoder, with proper language tokens."""
        encoding = self.tokenizer(
            texts, padding='longest', max_length=128, truncation=True,
            return_attention_mask=True, add_special_tokens=True,
            return_tensors="pt", return_length=True,
        )
        
        device = next(self.mbart.parameters()).device
        input_ids = encoding.input_ids.to(device)
        attention_mask = encoding.attention_mask.to(device)
        token_len = encoding.length.to(device)
        
        # Correct language tokens
        if src is not None:
            for i in range(input_ids.shape[0]):
                lang_code = self.SRC_TO_LANG.get(src[i], 'en_XX')
                lang_id = self.tokenizer.convert_tokens_to_ids(lang_code)
                input_ids[i, token_len[i] - 1] = lang_id
        
        encoder = self.mbart.get_encoder()
        encoder_output = encoder(input_ids=input_ids, attention_mask=attention_mask)
        
        return encoder_output.last_hidden_state, attention_mask

    # ---- GT latent extraction ----
    
    @torch.no_grad()
    def encode_motion(self, motion, lengths=None):
        """Encode GT motion to (B, 32, 256) latent using frozen AE encoder."""
        return self.autoencoder.encode(motion, lengths)

    # ---- Decode latent to motion ----
    
    def decode_latent(self, latent, target_length):
        """Decode (B, 32, 256) latent to motion using AE decoder + TRA."""
        if self.freeze_ae:
            with torch.no_grad():
                return self.autoencoder.decode(latent, target_length)
        else:
            return self.autoencoder.decode(latent, target_length)

    # ---- Seq2Seq forward (training with teacher forcing) ----
    
    def forward(self, texts: List[str], motion: torch.Tensor,
                lengths: List[int], src: List[str] = None):
        """
        Training forward with teacher forcing.
        
        Args:
            texts:   list[str] - text captions
            motion:  (B, T, 133) - GT motion
            lengths: list[int] - actual lengths
            src:     list[str] - dataset source
        Returns:
            dict with losses
        """
        B = motion.shape[0]
        T = motion.shape[1]
        
        # 1. GT latent from frozen AE encoder
        gt_latent = self.encode_motion(motion, lengths)  # (B, 32, 256)
        
        # 2. Encode text
        encoder_hidden, encoder_mask = self.encode_text(texts, src=src)  # (B, S, 1024)
        
        # 3. Prepare decoder input (teacher forcing: shifted right)
        # Project GT latent to mBart dim
        gt_projected = self.latent_to_mbart(gt_latent)  # (B, 32, 1024)
        gt_projected = gt_projected + self.latent_pos_embed  # add position info
        
        # Shift right: [BOS, latent_1, ..., latent_31]
        bos = self.bos_embed.expand(B, -1, -1)  # (B, 1, 1024)
        decoder_inputs = torch.cat([bos, gt_projected[:, :-1, :]], dim=1)  # (B, 32, 1024)
        
        # 4. mBart decoder forward
        decoder = self.mbart.get_decoder()
        decoder_output = decoder(
            inputs_embeds=decoder_inputs,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=encoder_mask,
        )
        hidden = decoder_output.last_hidden_state  # (B, 32, 1024)
        
        # 5. Regression head → predicted latent
        pred_latent = self.mbart_to_latent(hidden)  # (B, 32, 256)
        
        # 6. Losses
        losses = {}
        losses['loss_latent'] = F.smooth_l1_loss(pred_latent, gt_latent)
        
        # Per-token L2 distance for monitoring
        with torch.no_grad():
            per_token_l2 = (pred_latent - gt_latent).norm(dim=-1).mean()
            losses['per_token_l2'] = per_token_l2
        
        # Phase B: motion reconstruction loss
        if not self.freeze_ae:
            pred_motion = self.decode_latent(pred_latent, T)
            mask = torch.arange(T, device=motion.device).unsqueeze(0) < torch.tensor(lengths, device=motion.device).unsqueeze(1)
            mask = mask.unsqueeze(-1)
            losses['loss_motion'] = F.smooth_l1_loss(pred_motion * mask, motion * mask)
            # Velocity loss
            pred_vel = pred_motion[:, 1:] - pred_motion[:, :-1]
            gt_vel = motion[:, 1:] - motion[:, :-1]
            vel_mask = mask[:, 1:] & mask[:, :-1]
            losses['loss_vel'] = F.smooth_l1_loss(pred_vel * vel_mask, gt_vel * vel_mask)
        
        # Total loss
        if self.freeze_ae:
            losses['loss'] = losses['loss_latent']
        else:
            losses['loss'] = (losses['loss_latent']
                              + 1.0 * losses['loss_motion']
                              + 0.5 * losses.get('loss_vel', 0.0))
        
        return losses

    # ---- Generation (inference) ----
    
    @torch.no_grad()
    def generate(self, texts: List[str], target_lengths: Optional[List[int]] = None,
                 src: Optional[List[str]] = None):
        """
        Autoregressive generation of latent sequence.
        
        32 steps: each step predicts one (1, 256) latent vector.
        
        Returns:
            motions: list of (T_i, 133) tensors
            pred_latent: (B, 32, 256)
        """
        self.eval()
        B = len(texts)
        device = next(self.parameters()).device
        
        # 1. Encode text
        encoder_hidden, encoder_mask = self.encode_text(texts, src=src)
        
        # 2. Autoregressive decoding (32 steps)
        decoder = self.mbart.get_decoder()
        
        generated = []  # will collect (B, 1, 1024) per step
        current_input = self.bos_embed.expand(B, -1, -1)  # (B, 1, 1024)
        
        for step in range(self.ae_num_queries):
            # Add position embedding for current step
            pos = self.latent_pos_embed[:, :step + 1, :]  # (1, step+1, 1024)
            
            # Build decoder input: all generated so far + position
            if step == 0:
                dec_input = current_input + pos
            else:
                prev_projected = torch.stack(generated, dim=1)  # (B, step, 1024)
                dec_input = torch.cat([current_input, prev_projected], dim=1)  # (B, step+1, 1024)
                dec_input = dec_input + pos
            
            # Decoder forward
            decoder_output = decoder(
                inputs_embeds=dec_input,
                encoder_hidden_states=encoder_hidden,
                encoder_attention_mask=encoder_mask,
            )
            
            # Take last token's hidden state
            last_hidden = decoder_output.last_hidden_state[:, -1:, :]  # (B, 1, 1024)
            generated.append(last_hidden.squeeze(1))  # (B, 1024)
            
            # Project to latent for next step input
            last_latent = self.mbart_to_latent(last_hidden)  # (B, 1, 256)
            last_projected = self.latent_to_mbart(last_latent.squeeze(1)).unsqueeze(1)  # (B, 1, 1024)
            
            # This becomes part of the next input
            generated[-1] = last_projected.squeeze(1)  # store projected version
        
        # Reconstruct: stack all generated hidden states and project to latent
        all_hidden = torch.stack(generated, dim=1)  # (B, 32, 1024)
        # Re-run decoder once with full sequence for clean output
        full_input = torch.cat([self.bos_embed.expand(B, -1, -1), all_hidden[:, :-1, :]], dim=1)
        full_input = full_input + self.latent_pos_embed
        decoder_output = decoder(
            inputs_embeds=full_input,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=encoder_mask,
        )
        pred_latent = self.mbart_to_latent(decoder_output.last_hidden_state)  # (B, 32, 256)
        
        # 3. Decode to motion
        if target_lengths is None:
            target_lengths = [100] * B  # default 5 seconds at 20fps
        
        motions = []
        for i, length in enumerate(target_lengths):
            length = min(length, self.ae_max_seq_len)
            motion = self.autoencoder.decode(pred_latent[i:i+1], length)
            motions.append(motion[0])
        
        return motions, pred_latent


# =============================================================================
# Lightning Module
# =============================================================================

class Seq2SeqGeneratorLit(pl.LightningModule):
    def __init__(self, cfg, datamodule, **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=['datamodule', 'cfg'])
        self.cfg = cfg
        self.datamodule = datamodule
        
        gen_cfg = cfg.GENERATOR
        hot_cfg = cfg.HOT_QFORMER
        
        self.model = Seq2SeqLatentGenerator(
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
            freeze_mbart_encoder=gen_cfg.get('FREEZE_MBART_ENCODER', True),
            freeze_mbart_decoder=gen_cfg.get('FREEZE_MBART_DECODER', False),
            use_lora=gen_cfg.get('USE_LORA', False),
            lora_r=gen_cfg.get('LORA_R', 16),
            lora_alpha=gen_cfg.get('LORA_ALPHA', 32),
            lora_dropout=gen_cfg.get('LORA_DROPOUT', 0.05),
            freeze_ae=gen_cfg.FREEZE_AE,
            drop_rate=gen_cfg.get('DROP_RATE', 0.1),
        )
        
        self.feats2joints = datamodule.feats2joints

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
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in self.model.parameters())
        print(f"[Optimizer] Trainable: {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.1f}%)")
        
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