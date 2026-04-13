"""
Language-Guided Tokenizer for Sign Language Motion (LG-Tok-Sign)

Novel contribution: LG-Tok (arXiv 2602.08337) applied to decoupled
body/lhand/rhand codebooks for sign language production.

Architecture:
  Encoder: motion(133) + text → shared Transformer → 3 VQ codebooks
  Decoder: codes + text cross-attention → motion(133) reconstruction

Key design:
  - Shared Transformer encoder for body/lhand/rhand coordination
  - Separate VQ codebooks per body part (body/lhand/rhand)
  - XLM-RoBERTa-base for multilingual text (en/zh/de)
  - Language-drop: 20% chance text is dropped during training
  - Decoder uses cross-attention to BOTH codes and text (LG-Tok key)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# PyTorch 2.6+ compat
_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, 'weights_only': False})


# =============================================================================
# Vector Quantizer with EMA updates
# =============================================================================

class VectorQuantizer(nn.Module):
    def __init__(self, num_codes, dim, commitment_weight=0.25, ema_decay=0.99):
        super().__init__()
        self.num_codes = num_codes
        self.dim = dim
        self.commitment_weight = commitment_weight
        self.ema_decay = ema_decay

        self.codebook = nn.Embedding(num_codes, dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

        # EMA
        self.register_buffer('ema_cluster_size', torch.zeros(num_codes))
        self.register_buffer('ema_embed_sum', self.codebook.weight.data.clone())
        self.register_buffer('inited', torch.tensor(False))

    def forward(self, z):
        """
        z: (B, T, D)
        Returns: quantized (B, T, D), codes (B, T), commit_loss, codebook_usage
        """
        B, T, D = z.shape
        flat = z.reshape(-1, D)  # (B*T, D)

        # Distances
        dist = (
            flat.pow(2).sum(dim=-1, keepdim=True)
            - 2 * flat @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(dim=-1, keepdim=True).t()
        )
        codes = dist.argmin(dim=-1)  # (B*T,)
        quantized = self.codebook(codes).reshape(B, T, D)

        # EMA update
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(codes, self.num_codes).float()
                cluster_size = onehot.sum(dim=0)
                embed_sum = onehot.t() @ flat

                self.ema_cluster_size.mul_(self.ema_decay).add_(
                    cluster_size, alpha=1 - self.ema_decay)
                self.ema_embed_sum.mul_(self.ema_decay).add_(
                    embed_sum, alpha=1 - self.ema_decay)

                n = self.ema_cluster_size.sum()
                cluster_size_smooth = (
                    (self.ema_cluster_size + 1e-5)
                    / (n + self.num_codes * 1e-5) * n
                )
                self.codebook.weight.data.copy_(
                    self.ema_embed_sum / cluster_size_smooth.unsqueeze(1)
                )

        # Losses
        commit_loss = F.mse_loss(z, quantized.detach()) * self.commitment_weight

        # Straight-through
        quantized = z + (quantized - z).detach()

        # Usage stats
        codes_reshaped = codes.reshape(B, T)
        usage = len(codes.unique()) / self.num_codes

        return quantized, codes_reshaped, commit_loss, usage


# =============================================================================
# Sinusoidal positional encoding
# =============================================================================

class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, D)

    def forward(self, T):
        return self.pe[:, :T]


# =============================================================================
# Transformer blocks
# =============================================================================

class EncoderLayer(nn.Module):
    """Standard Transformer encoder layer (self-attention + FFN)."""
    def __init__(self, d_model, n_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        h = self.norm1(x)
        h, _ = self.self_attn(h, h, h, key_padding_mask=key_padding_mask)
        x = x + self.drop1(h)
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderLayer(nn.Module):
    """Transformer decoder: self-attn + cross-attn(codes) + cross-attn(text) + FFN."""
    def __init__(self, d_model, n_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn_codes = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.cross_attn_text = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop3 = nn.Dropout(dropout)

        self.norm4 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, code_emb, text_emb, text_pad_mask=None):
        # Self-attention
        h = self.norm1(x)
        h, _ = self.self_attn(h, h, h)
        x = x + self.drop1(h)

        # Cross-attention to codes
        h = self.norm2(x)
        h, _ = self.cross_attn_codes(h, code_emb, code_emb)
        x = x + self.drop2(h)

        # Cross-attention to text
        h = self.norm3(x)
        h, _ = self.cross_attn_text(h, text_emb, text_emb, key_padding_mask=text_pad_mask)
        x = x + self.drop3(h)

        # FFN
        x = x + self.ffn(self.norm4(x))
        return x


# =============================================================================
# LG-Tokenizer Encoder
# =============================================================================

class LGEncoder(nn.Module):
    """
    Language-Guided Encoder.
    
    Input: motion (B, T, 133) + text_emb (B, S, D)
    Output: 3 sets of quantized codes (body/lhand/rhand)
    
    Process:
      1. Project motion → d_model
      2. Concat [text_emb, motion_emb, learnable_queries]
      3. Transformer self-attention over full sequence
      4. Extract query outputs → project to 3 heads → VQ quantize each
    """

    def __init__(
        self,
        motion_dim=133,
        d_model=512,
        n_heads=8,
        n_layers=6,
        ff_dim=2048,
        dropout=0.1,
        max_motion_len=400,
        down_factor=4,
        num_codes=512,
        vq_commitment=0.25,
    ):
        super().__init__()
        self.d_model = d_model
        self.down_factor = down_factor
        max_token_len = max_motion_len // down_factor

        # Motion projection
        self.motion_proj = nn.Linear(motion_dim, d_model)
        self.motion_pe = SinusoidalPE(d_model, max_motion_len)

        # Learnable query tokens (for compressed output)
        self.query_tokens = nn.Parameter(torch.zeros(1, max_token_len, d_model))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        self.query_pe = SinusoidalPE(d_model, max_token_len)

        # Segment embeddings: text=0, motion=1, query=2
        self.segment_embed = nn.Embedding(3, d_model)

        # Transformer encoder
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # Per-part projection heads (before VQ)
        self.proj_body = nn.Linear(d_model, d_model)
        self.proj_lhand = nn.Linear(d_model, d_model)
        self.proj_rhand = nn.Linear(d_model, d_model)

        # VQ codebooks
        self.vq_body = VectorQuantizer(num_codes, d_model, vq_commitment)
        self.vq_lhand = VectorQuantizer(num_codes, d_model, vq_commitment)
        self.vq_rhand = VectorQuantizer(num_codes, d_model, vq_commitment)

    def forward(self, motion, text_emb, text_pad_mask=None, lengths=None):
        """
        motion:       (B, T, 133)
        text_emb:     (B, S, D) — already projected to d_model
        text_pad_mask: (B, S) — True for PAD positions
        lengths:      list[int] — actual motion lengths
        
        Returns: dict with quantized, codes, losses, usage for each part
        """
        B, T, _ = motion.shape
        T_tok = T // self.down_factor  # token sequence length

        # Project motion
        motion_emb = self.motion_proj(motion) + self.motion_pe(T)  # (B, T, D)

        # Queries
        queries = self.query_tokens[:, :T_tok].expand(B, -1, -1)
        queries = queries + self.query_pe(T_tok)

        S = text_emb.shape[1]

        # Add segment embeddings
        seg_text = self.segment_embed(torch.zeros(B, S, dtype=torch.long, device=motion.device))
        seg_motion = self.segment_embed(torch.ones(B, T, dtype=torch.long, device=motion.device))
        seg_query = self.segment_embed(torch.full((B, T_tok), 2, dtype=torch.long, device=motion.device))

        text_emb = text_emb + seg_text
        motion_emb = motion_emb + seg_motion
        queries = queries + seg_query

        # Concat: [text, motion, queries]
        full_seq = torch.cat([text_emb, motion_emb, queries], dim=1)  # (B, S+T+T_tok, D)

        # Build padding mask for full sequence
        if text_pad_mask is not None:
            motion_pad = torch.zeros(B, T, dtype=torch.bool, device=motion.device)
            query_pad = torch.zeros(B, T_tok, dtype=torch.bool, device=motion.device)
            # Mask motion padding based on lengths
            if lengths is not None:
                for i, l in enumerate(lengths):
                    motion_pad[i, l:] = True
            full_pad_mask = torch.cat([text_pad_mask, motion_pad, query_pad], dim=1)
        else:
            full_pad_mask = None

        # Transformer encoder
        h = full_seq
        for layer in self.layers:
            h = layer(h, key_padding_mask=full_pad_mask)
        h = self.final_norm(h)

        # Extract query outputs (last T_tok positions)
        query_out = h[:, S + T:]  # (B, T_tok, D)

        # Project to per-part spaces and quantize
        z_body = self.proj_body(query_out)
        z_lhand = self.proj_lhand(query_out)
        z_rhand = self.proj_rhand(query_out)

        q_body, c_body, loss_body, usage_body = self.vq_body(z_body)
        q_lhand, c_lhand, loss_lhand, usage_lhand = self.vq_lhand(z_lhand)
        q_rhand, c_rhand, loss_rhand, usage_rhand = self.vq_rhand(z_rhand)

        return {
            'quantized_body': q_body, 'codes_body': c_body,
            'quantized_lhand': q_lhand, 'codes_lhand': c_lhand,
            'quantized_rhand': q_rhand, 'codes_rhand': c_rhand,
            'commit_loss': loss_body + loss_lhand + loss_rhand,
            'usage_body': usage_body, 'usage_lhand': usage_lhand, 'usage_rhand': usage_rhand,
        }


# =============================================================================
# LG-Detokenizer (Decoder)
# =============================================================================

class LGDecoder(nn.Module):
    """
    Language-Guided Decoder.
    
    Input: body/lhand/rhand code embeddings + text embeddings
    Output: reconstructed motion (B, T, 133)
    
    Process:
      1. Fuse 3 code embeddings → (B, T_tok, D)
      2. Learnable recovery tokens (B, T, D)
      3. Transformer decoder with cross-attn to codes + text
      4. Project → motion (B, T, 133)
    """

    def __init__(
        self,
        motion_dim=133,
        d_model=512,
        n_heads=8,
        n_layers=6,
        ff_dim=2048,
        dropout=0.1,
        max_motion_len=400,
    ):
        super().__init__()
        self.d_model = d_model

        # Code fusion
        self.code_fuse = nn.Linear(d_model * 3, d_model)

        # Recovery tokens (like HoT's TRA)
        self.recovery_tokens = nn.Parameter(torch.zeros(1, max_motion_len, d_model))
        nn.init.trunc_normal_(self.recovery_tokens, std=0.02)
        self.recovery_pe = SinusoidalPE(d_model, max_motion_len)

        # Transformer decoder
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # Output projection
        self.output_proj = nn.Linear(d_model, motion_dim)

    def forward(self, q_body, q_lhand, q_rhand, text_emb, target_len, text_pad_mask=None):
        """
        q_body/q_lhand/q_rhand: (B, T_tok, D) — quantized code embeddings
        text_emb:     (B, S, D) — text embeddings (projected)
        target_len:   int — target motion length T
        text_pad_mask: (B, S) — True for PAD
        
        Returns: motion (B, T, 133)
        """
        B = q_body.shape[0]

        # Fuse code embeddings
        code_cat = torch.cat([q_body, q_lhand, q_rhand], dim=-1)  # (B, T_tok, 3D)
        code_emb = self.code_fuse(code_cat)  # (B, T_tok, D)

        # Recovery tokens
        rec = self.recovery_tokens[:, :target_len].expand(B, -1, -1)
        rec = rec + self.recovery_pe(target_len)

        # Transformer decoder
        h = rec
        for layer in self.layers:
            h = layer(h, code_emb, text_emb, text_pad_mask)
        h = self.final_norm(h)

        # Project to motion
        motion = self.output_proj(h)  # (B, T, 133)
        return motion


# =============================================================================
# Full LG-Tokenizer Model
# =============================================================================

class LGTokenizerModel(nn.Module):
    """
    Full Language-Guided Tokenizer for Sign Language.
    
    Combines:
      - XLM-RoBERTa text encoder (multilingual)
      - LG-Encoder with 3 VQ codebooks
      - LG-Decoder with text cross-attention
      - Language-drop for text-free generation support
    """

    def __init__(
        self,
        # Text encoder
        text_model_name='xlm-roberta-base',
        freeze_text_encoder=False,
        # Architecture
        motion_dim=133,
        d_model=512,
        n_heads=8,
        enc_layers=6,
        dec_layers=6,
        ff_dim=2048,
        dropout=0.1,
        max_motion_len=400,
        down_factor=4,
        # VQ
        num_codes=512,
        vq_commitment=0.25,
        # Training
        lang_drop_prob=0.2,
    ):
        super().__init__()
        self.lang_drop_prob = lang_drop_prob
        self.d_model = d_model
        self.down_factor = down_factor

        # ── Text encoder ──
        from transformers import XLMRobertaModel, XLMRobertaTokenizer
        self.text_tokenizer = XLMRobertaTokenizer.from_pretrained(text_model_name)
        self.text_encoder = XLMRobertaModel.from_pretrained(text_model_name)
        text_dim = self.text_encoder.config.hidden_size  # 768

        if freeze_text_encoder:
            for p in self.text_encoder.parameters():
                p.requires_grad_(False)

        self.text_proj = nn.Linear(text_dim, d_model)

        # ── Encoder ──
        self.encoder = LGEncoder(
            motion_dim=motion_dim, d_model=d_model, n_heads=n_heads,
            n_layers=enc_layers, ff_dim=ff_dim, dropout=dropout,
            max_motion_len=max_motion_len, down_factor=down_factor,
            num_codes=num_codes, vq_commitment=vq_commitment,
        )

        # ── Decoder ──
        self.decoder = LGDecoder(
            motion_dim=motion_dim, d_model=d_model, n_heads=n_heads,
            n_layers=dec_layers, ff_dim=ff_dim, dropout=dropout,
            max_motion_len=max_motion_len,
        )

        self._print_params()

    def _print_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        text_params = sum(p.numel() for p in self.text_encoder.parameters())
        enc_params = sum(p.numel() for p in self.encoder.parameters())
        dec_params = sum(p.numel() for p in self.decoder.parameters())
        print(f"[LG-Tokenizer] Total: {total/1e6:.1f}M, Trainable: {trainable/1e6:.1f}M")
        print(f"  Text encoder: {text_params/1e6:.1f}M")
        print(f"  LG-Encoder: {enc_params/1e6:.1f}M")
        print(f"  LG-Decoder: {dec_params/1e6:.1f}M")

    def encode_text(self, texts, device):
        """Encode text with language-drop."""
        # Language-drop: replace text with empty string
        if self.training and self.lang_drop_prob > 0:
            texts = [
                '' if torch.rand(1).item() < self.lang_drop_prob else t
                for t in texts
            ]

        encoding = self.text_tokenizer(
            texts, padding=True, truncation=True,
            max_length=128, return_tensors='pt',
        )
        input_ids = encoding.input_ids.to(device)
        attention_mask = encoding.attention_mask.to(device)

        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_emb = self.text_proj(text_out.last_hidden_state)  # (B, S, d_model)
        text_pad_mask = (attention_mask == 0)  # True = PAD

        return text_emb, text_pad_mask

    def forward(self, motion, texts, lengths=None):
        """
        motion:  (B, T, 133) — normalized SMPL-X motion
        texts:   list[str] — multilingual text descriptions
        lengths: list[int] — actual motion lengths
        
        Returns: dict with recon_motion, codes, losses
        """
        B, T, _ = motion.shape
        device = motion.device

        # Align T to down_factor
        T_aligned = (T // self.down_factor) * self.down_factor
        if T_aligned < T:
            motion = motion[:, :T_aligned]
            T = T_aligned
            if lengths is not None:
                lengths = [min(l, T) for l in lengths]

        # Encode text
        text_emb, text_pad_mask = self.encode_text(texts, device)

        # Encode motion → quantized codes
        enc_out = self.encoder(motion, text_emb, text_pad_mask, lengths)

        # Decode codes + text → reconstructed motion
        recon = self.decoder(
            enc_out['quantized_body'],
            enc_out['quantized_lhand'],
            enc_out['quantized_rhand'],
            text_emb, T, text_pad_mask,
        )

        return {
            'recon_motion': recon,          # (B, T, 133)
            'gt_motion': motion,            # (B, T, 133)
            'codes_body': enc_out['codes_body'],
            'codes_lhand': enc_out['codes_lhand'],
            'codes_rhand': enc_out['codes_rhand'],
            'commit_loss': enc_out['commit_loss'],
            'usage_body': enc_out['usage_body'],
            'usage_lhand': enc_out['usage_lhand'],
            'usage_rhand': enc_out['usage_rhand'],
        }

    @torch.no_grad()
    def encode(self, motion, texts, lengths=None):
        """Encode motion to discrete codes (for precomputing tokens)."""
        B, T, _ = motion.shape
        device = motion.device
        T_aligned = (T // self.down_factor) * self.down_factor
        motion = motion[:, :T_aligned]
        if lengths is not None:
            lengths = [min(l, T_aligned) for l in lengths]

        text_emb, text_pad_mask = self.encode_text(texts, device)
        enc_out = self.encoder(motion, text_emb, text_pad_mask, lengths)
        return {
            'codes_body': enc_out['codes_body'],
            'codes_lhand': enc_out['codes_lhand'],
            'codes_rhand': enc_out['codes_rhand'],
        }

    @torch.no_grad()
    def decode(self, codes_body, codes_lhand, codes_rhand, texts, target_len):
        """Decode discrete codes back to motion."""
        device = codes_body.device

        text_emb, text_pad_mask = self.encode_text(texts, device)

        q_body = self.encoder.vq_body.codebook(codes_body)
        q_lhand = self.encoder.vq_lhand.codebook(codes_lhand)
        q_rhand = self.encoder.vq_rhand.codebook(codes_rhand)

        recon = self.decoder(q_body, q_lhand, q_rhand, text_emb, target_len, text_pad_mask)
        return recon


# =============================================================================
# Loss function
# =============================================================================

class LGTokenizerLoss(nn.Module):
    def __init__(self, lambda_rec=1.0, lambda_vel=0.5, lambda_commit=0.02,
                 lambda_part_rec=1.0):
        super().__init__()
        self.lambda_rec = lambda_rec
        self.lambda_vel = lambda_vel
        self.lambda_commit = lambda_commit
        self.lambda_part_rec = lambda_part_rec

    def forward(self, output, lengths=None):
        recon = output['recon_motion']
        gt = output['gt_motion']
        B, T, D = gt.shape

        # Build mask from lengths
        if lengths is not None:
            mask = torch.arange(T, device=gt.device).unsqueeze(0) < torch.tensor(
                lengths, device=gt.device).unsqueeze(1)
            mask = mask.unsqueeze(-1).float()  # (B, T, 1)
        else:
            mask = torch.ones(B, T, 1, device=gt.device)

        # Reconstruction loss (L1 smooth)
        recon_loss = F.smooth_l1_loss(recon * mask, gt * mask, reduction='sum')
        recon_loss = recon_loss / mask.sum().clamp(min=1)

        # Per-part reconstruction loss
        body_loss = F.smooth_l1_loss(
            recon[:, :, :43] * mask, gt[:, :, :43] * mask, reduction='sum')
        lhand_loss = F.smooth_l1_loss(
            recon[:, :, 43:88] * mask, gt[:, :, 43:88] * mask, reduction='sum')
        rhand_loss = F.smooth_l1_loss(
            recon[:, :, 88:133] * mask, gt[:, :, 88:133] * mask, reduction='sum')
        part_loss = (body_loss + lhand_loss + rhand_loss) / mask.sum().clamp(min=1)

        # Velocity loss
        if T > 1:
            vel_gt = gt[:, 1:] - gt[:, :-1]
            vel_recon = recon[:, 1:] - recon[:, :-1]
            vel_mask = mask[:, 1:]
            vel_loss = F.smooth_l1_loss(
                vel_recon * vel_mask, vel_gt * vel_mask, reduction='sum')
            vel_loss = vel_loss / vel_mask.sum().clamp(min=1)
        else:
            vel_loss = torch.tensor(0.0, device=gt.device)

        # Commitment loss (from VQ)
        commit_loss = output['commit_loss']

        # Total
        total = (self.lambda_rec * recon_loss
                 + self.lambda_part_rec * part_loss
                 + self.lambda_vel * vel_loss
                 + self.lambda_commit * commit_loss)

        return {
            'loss': total,
            'recon_loss': recon_loss.detach(),
            'part_loss': part_loss.detach(),
            'vel_loss': vel_loss.detach(),
            'commit_loss': commit_loss.detach(),
            'body_loss': body_loss.detach() / mask.sum().clamp(min=1),
            'lhand_loss': lhand_loss.detach() / mask.sum().clamp(min=1),
            'rhand_loss': rhand_loss.detach() / mask.sum().clamp(min=1),
        }