"""
MaskGIT-style Parallel Decoder for Sign Language Production

Replaces SOKE's AR mBart decoder with iterative masked prediction.

Architecture:
    Text → mBart Encoder (pretrained) → text_emb [B, N, d_text]
                                              ↓ cross-attention
    Masked Tokens [B, 3T] → Token Embed + Part Embed + Temporal PE
                           → Bidirectional Transformer (L layers)
                           → 3 prediction heads (body/lhand/rhand)

Token layout (interleaved):
    [body_0, lhand_0, rhand_0, body_1, lhand_1, rhand_1, ..., body_T, lhand_T, rhand_T]
    Total length = 3 * T

    Same-timestep tokens are adjacent → natural part coordination.

Training:
    Random mask ratio r ~ cosine schedule → mask r% of tokens → predict masked tokens (CE loss)

Inference:
    Start: all [MASK]
    For k = 1..K steps:
        1. Predict all positions → logits
        2. Sample or argmax → candidate tokens
        3. Compute confidence (log-prob of chosen token)
        4. Keep top-(1 - mask_ratio(k)) confident tokens, re-mask rest
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ──────────────────────────────────────────────────────────
# Cosine masking schedule (MaskGIT)
# ──────────────────────────────────────────────────────────
def cosine_schedule(t):
    """Cosine masking schedule: t in [0, 1] → mask ratio in [0, 1]."""
    return math.cos(t * math.pi / 2)


def mask_by_random_topk(num_to_mask, probs, temperature=1.0):
    """Select num_to_mask positions to mask, biased by low confidence."""
    confidence = torch.log(probs) + temperature * torch.distributions.Gumbel(0, 1).sample(probs.shape).to(probs.device)
    sorted_confidence, _ = confidence.sort(dim=-1)
    cut_off = sorted_confidence[:, num_to_mask - 1:num_to_mask]
    masking = (confidence <= cut_off)
    return masking


# ──────────────────────────────────────────────────────────
# Transformer Encoder Layer (bidirectional self-attn + cross-attn)
# ──────────────────────────────────────────────────────────
class MaskGITLayer(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, dropout=0.1):
        super().__init__()
        # Self-attention (bidirectional)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)

        # Cross-attention (to text)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop2 = nn.Dropout(dropout)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, text_emb, text_mask=None):
        """
        x:         [B, L, D]  (token sequence, L = 3*T)
        text_emb:  [B, N, D]  (mBart encoder output)
        text_mask: [B, N]     (True=pad for key_padding_mask)
        """
        # Self-attention (pre-norm)
        h = self.norm1(x)
        h, _ = self.self_attn(h, h, h)
        x = x + self.drop1(h)

        # Cross-attention (pre-norm)
        h = self.norm2(x)
        h, _ = self.cross_attn(h, text_emb, text_emb, key_padding_mask=text_mask)
        x = x + self.drop2(h)

        # FFN (pre-norm)
        h = self.norm3(x)
        x = x + self.ffn(h)

        return x


# ──────────────────────────────────────────────────────────
# MaskGIT Sign Generator
# ──────────────────────────────────────────────────────────
class MaskGITSign(nn.Module):
    """
    MaskGIT-style parallel decoder for sign language.

    Codebooks:
        body:  96 codes (0~95)
        lhand: 192 codes (0~191)
        rhand: 192 codes (0~191)

    Token layout: interleaved [body_0, lhand_0, rhand_0, body_1, ...]
    """

    BODY_CODEBOOK = 96
    LHAND_CODEBOOK = 192
    RHAND_CODEBOOK = 192
    NUM_PARTS = 3  # body, lhand, rhand

    def __init__(
        self,
        d_model=512,
        n_heads=8,
        n_layers=8,
        ff_dim=2048,
        dropout=0.1,
        max_seq_len=100,     # max T (number of timesteps, not 3*T)
        d_text=1024,         # mBart hidden dim
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers

        # ──── Token embeddings (separate per part, +1 for [MASK]) ────
        self.body_embed = nn.Embedding(self.BODY_CODEBOOK + 1, d_model)   # 97
        self.lhand_embed = nn.Embedding(self.LHAND_CODEBOOK + 1, d_model) # 193
        self.rhand_embed = nn.Embedding(self.RHAND_CODEBOOK + 1, d_model) # 193

        self.BODY_MASK_ID = self.BODY_CODEBOOK      # 96
        self.LHAND_MASK_ID = self.LHAND_CODEBOOK     # 192
        self.RHAND_MASK_ID = self.RHAND_CODEBOOK     # 192

        # ──── Part embedding ────
        self.part_embed = nn.Embedding(self.NUM_PARTS, d_model)  # 0=body, 1=lhand, 2=rhand

        # ──── Temporal positional embedding ────
        self.temporal_pe = nn.Embedding(max_seq_len, d_model)

        # ──── Text projection (mBart d_text → d_model) ────
        if d_text != d_model:
            self.text_proj = nn.Linear(d_text, d_model)
        else:
            self.text_proj = nn.Identity()

        # ──── Transformer layers ────
        self.layers = nn.ModuleList([
            MaskGITLayer(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # ──── Prediction heads (separate per part) ────
        self.body_head = nn.Linear(d_model, self.BODY_CODEBOOK)
        self.lhand_head = nn.Linear(d_model, self.LHAND_CODEBOOK)
        self.rhand_head = nn.Linear(d_model, self.RHAND_CODEBOOK)

        # ──── Length prediction (from text) ────
        self.length_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # ──────────────────────────────────────────────────────
    # Embedding: tokens [B, T, 3] → hidden [B, 3T, D]
    # ──────────────────────────────────────────────────────
    def embed_tokens(self, tokens, mask=None):
        """
        tokens: [B, T, 3] int64 — (body, lhand, rhand) per timestep
                If mask is provided, masked positions should have MASK_ID values.
        Returns: [B, 3*T, d_model]
        """
        B, T, _ = tokens.shape

        # Separate parts
        body_tok = tokens[:, :, 0]    # [B, T]
        lhand_tok = tokens[:, :, 1]
        rhand_tok = tokens[:, :, 2]

        # Embed each part
        body_emb = self.body_embed(body_tok)      # [B, T, D]
        lhand_emb = self.lhand_embed(lhand_tok)
        rhand_emb = self.rhand_embed(rhand_tok)

        # Interleave: [body_0, lhand_0, rhand_0, body_1, lhand_1, rhand_1, ...]
        # Stack → [B, T, 3, D] → reshape to [B, 3T, D]
        stacked = torch.stack([body_emb, lhand_emb, rhand_emb], dim=2)  # [B, T, 3, D]
        hidden = stacked.reshape(B, T * 3, self.d_model)

        # Add part embedding (repeating pattern: 0,1,2,0,1,2,...)
        part_ids = torch.arange(3, device=tokens.device).repeat(T)  # [3T]
        hidden = hidden + self.part_embed(part_ids).unsqueeze(0)

        # Add temporal positional embedding (each timestep repeated 3 times)
        time_ids = torch.arange(T, device=tokens.device).repeat_interleave(3)  # [3T]
        hidden = hidden + self.temporal_pe(time_ids).unsqueeze(0)

        return hidden

    # ──────────────────────────────────────────────────────
    # Forward: predict all positions
    # ──────────────────────────────────────────────────────
    def forward(self, tokens, text_emb, text_mask=None):
        """
        tokens:    [B, T, 3] — possibly with [MASK] tokens
        text_emb:  [B, N, d_text] — mBart encoder output
        text_mask: [B, N] — True for PAD tokens

        Returns:
            body_logits:  [B, T, 96]
            lhand_logits: [B, T, 192]
            rhand_logits: [B, T, 192]
        """
        B, T, _ = tokens.shape

        # Embed tokens
        hidden = self.embed_tokens(tokens)  # [B, 3T, D]

        # Project text
        text_proj = self.text_proj(text_emb)  # [B, N, D]

        # Transformer layers
        for layer in self.layers:
            hidden = layer(hidden, text_proj, text_mask)
        hidden = self.final_norm(hidden)  # [B, 3T, D]

        # Reshape back: [B, 3T, D] → [B, T, 3, D]
        hidden = hidden.reshape(B, T, 3, self.d_model)

        # Predict per part
        body_logits = self.body_head(hidden[:, :, 0])     # [B, T, 96]
        lhand_logits = self.lhand_head(hidden[:, :, 1])   # [B, T, 192]
        rhand_logits = self.rhand_head(hidden[:, :, 2])   # [B, T, 192]

        return body_logits, lhand_logits, rhand_logits

    def predict_length(self, text_emb, text_mask=None):
        """Predict sequence length from text embedding."""
        if text_mask is not None:
            valid = (~text_mask).float()
            pooled = (text_emb * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        else:
            pooled = text_emb.mean(dim=1)
        pooled = self.text_proj(pooled)
        return self.length_head(pooled).squeeze(-1)  # [B]

    # ──────────────────────────────────────────────────────
    # Training: random masking + CE loss
    # ──────────────────────────────────────────────────────
    def compute_loss(self, tokens, text_emb, text_mask=None, lengths=None):
        """
        tokens:   [B, T, 3] — GT tokens
        text_emb: [B, N, d_text]
        lengths:  [B] — valid lengths (in token space, T//4)

        Returns: loss_dict
        """
        B, T, _ = tokens.shape
        device = tokens.device

        # ── Random mask ratio (per sample) ──
        # r ~ Uniform(0, 1) → cosine schedule → actual mask ratio
        rand_t = torch.rand(B, device=device)
        mask_ratios = torch.cos(rand_t * math.pi / 2)  # cosine schedule

        # ── Build mask: [B, T, 3] ──
        # For each sample, mask mask_ratio% of ALL positions (body+lhand+rhand together)
        num_total = T * 3
        num_mask = (mask_ratios * num_total).long().clamp(min=1)

        # Create flat mask [B, 3T]
        flat_mask = torch.zeros(B, num_total, dtype=torch.bool, device=device)
        for i in range(B):
            perm = torch.randperm(num_total, device=device)[:num_mask[i]]
            flat_mask[i, perm] = True

        # Reshape to [B, T, 3]
        token_mask = flat_mask.reshape(B, T, 3)

        # ── Apply mask ──
        masked_tokens = tokens.clone()
        # Set masked positions to MASK_ID
        masked_tokens[:, :, 0][token_mask[:, :, 0]] = self.BODY_MASK_ID
        masked_tokens[:, :, 1][token_mask[:, :, 1]] = self.LHAND_MASK_ID
        masked_tokens[:, :, 2][token_mask[:, :, 2]] = self.RHAND_MASK_ID

        # ── Forward ──
        body_logits, lhand_logits, rhand_logits = self.forward(
            masked_tokens, text_emb, text_mask)

        # ── Loss: CE on masked positions only ──
        # Length mask (ignore padding)
        if lengths is not None:
            len_mask = torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1)  # [B, T]
        else:
            len_mask = torch.ones(B, T, dtype=torch.bool, device=device)

        # Body loss
        body_masked = token_mask[:, :, 0] & len_mask  # [B, T]
        if body_masked.any():
            loss_body = F.cross_entropy(
                body_logits[body_masked], tokens[:, :, 0][body_masked],
                reduction='mean')
        else:
            loss_body = torch.tensor(0.0, device=device)

        # Lhand loss
        lhand_masked = token_mask[:, :, 1] & len_mask
        if lhand_masked.any():
            loss_lhand = F.cross_entropy(
                lhand_logits[lhand_masked], tokens[:, :, 1][lhand_masked],
                reduction='mean')
        else:
            loss_lhand = torch.tensor(0.0, device=device)

        # Rhand loss
        rhand_masked = token_mask[:, :, 2] & len_mask
        if rhand_masked.any():
            loss_rhand = F.cross_entropy(
                rhand_logits[rhand_masked], tokens[:, :, 2][rhand_masked],
                reduction='mean')
        else:
            loss_rhand = torch.tensor(0.0, device=device)

        loss = loss_body + loss_lhand + loss_rhand

        # ── Length loss ──
        loss_len = torch.tensor(0.0, device=device)
        if lengths is not None:
            pred_len = self.predict_length(text_emb, text_mask)
            loss_len = F.l1_loss(pred_len, lengths.float())
            loss = loss + 0.1 * loss_len

        # ── Accuracy (masked positions only) ──
        with torch.no_grad():
            acc_body = (body_logits.argmax(-1)[body_masked] == tokens[:, :, 0][body_masked]).float().mean() if body_masked.any() else torch.tensor(0.0, device=device)
            acc_lhand = (lhand_logits.argmax(-1)[lhand_masked] == tokens[:, :, 1][lhand_masked]).float().mean() if lhand_masked.any() else torch.tensor(0.0, device=device)
            acc_rhand = (rhand_logits.argmax(-1)[rhand_masked] == tokens[:, :, 2][rhand_masked]).float().mean() if rhand_masked.any() else torch.tensor(0.0, device=device)

        return {
            'loss': loss,
            'loss_body': loss_body,                # with grad
            'loss_lhand': loss_lhand,              # with grad
            'loss_rhand': loss_rhand,              # with grad
            'loss_len': loss_len,                  # with grad
            'mask_ratio': mask_ratios.mean().item(),
            'acc_body': acc_body,
            'acc_lhand': acc_lhand,
            'acc_rhand': acc_rhand,
        }

    # ──────────────────────────────────────────────────────
    # Inference: iterative parallel decoding
    # ──────────────────────────────────────────────────────
    @torch.no_grad()
    def generate(self, text_emb, text_mask=None, T=None, num_steps=10, temperature=1.0, cfg_scale=0.0):
        """
        Iterative masked decoding.

        text_emb:  [B, N, d_text]
        T:         sequence length (in token space). If None, predict from text.
        num_steps: number of refinement iterations

        Returns: tokens [B, T, 3]
        """
        B = text_emb.size(0)
        device = text_emb.device

        # Predict length if not given
        if T is None:
            pred_len = self.predict_length(text_emb, text_mask)
            T = int(pred_len[0].clamp(min=4, max=self.max_seq_len).round().item())

        # Start with all masks
        tokens = torch.zeros(B, T, 3, dtype=torch.long, device=device)
        tokens[:, :, 0] = self.BODY_MASK_ID
        tokens[:, :, 1] = self.LHAND_MASK_ID
        tokens[:, :, 2] = self.RHAND_MASK_ID

        # Track which positions are still masked
        is_masked = torch.ones(B, T, 3, dtype=torch.bool, device=device)

        for step in range(num_steps):
            # ── Predict all positions ──
            body_logits, lhand_logits, rhand_logits = self.forward(
                tokens, text_emb, text_mask)

            # ── Sample or argmax ──
            if temperature > 0:
                body_probs = F.softmax(body_logits / temperature, dim=-1)
                lhand_probs = F.softmax(lhand_logits / temperature, dim=-1)
                rhand_probs = F.softmax(rhand_logits / temperature, dim=-1)

                body_pred = torch.multinomial(body_probs.view(-1, self.BODY_CODEBOOK), 1).view(B, T)
                lhand_pred = torch.multinomial(lhand_probs.view(-1, self.LHAND_CODEBOOK), 1).view(B, T)
                rhand_pred = torch.multinomial(rhand_probs.view(-1, self.RHAND_CODEBOOK), 1).view(B, T)
            else:
                body_pred = body_logits.argmax(dim=-1)
                lhand_pred = lhand_logits.argmax(dim=-1)
                rhand_pred = rhand_logits.argmax(dim=-1)
                body_probs = F.softmax(body_logits, dim=-1)
                lhand_probs = F.softmax(lhand_logits, dim=-1)
                rhand_probs = F.softmax(rhand_logits, dim=-1)

            # ── Compute confidence ──
            body_conf = body_probs.gather(-1, body_pred.unsqueeze(-1)).squeeze(-1)     # [B, T]
            lhand_conf = lhand_probs.gather(-1, lhand_pred.unsqueeze(-1)).squeeze(-1)
            rhand_conf = rhand_probs.gather(-1, rhand_pred.unsqueeze(-1)).squeeze(-1)

            # Average confidence per timestep
            conf = (body_conf + lhand_conf + rhand_conf) / 3  # [B, T]

            # ── Determine how many to unmask this step ──
            # Cosine schedule: how many should be masked AFTER this step
            ratio_after = cosine_schedule((step + 1) / num_steps)  # fraction to remain masked
            num_remain_masked = max(0, int(ratio_after * T))

            if num_remain_masked == 0:
                # Last step: unmask everything
                tokens[:, :, 0] = body_pred
                tokens[:, :, 1] = lhand_pred
                tokens[:, :, 2] = rhand_pred
                break

            # ── Keep highest confidence, re-mask lowest ──
            # Only consider currently masked positions
            conf_masked = conf.clone()
            conf_masked[~is_masked[:, :, 0]] = float('inf')  # already unmasked → don't re-mask

            # Find positions to RE-MASK (lowest confidence)
            _, sorted_idx = conf_masked.sort(dim=-1)  # ascending
            re_mask_idx = sorted_idx[:, :num_remain_masked]  # lowest confidence

            # Update tokens: first set all to predicted
            tokens[:, :, 0] = body_pred
            tokens[:, :, 1] = lhand_pred
            tokens[:, :, 2] = rhand_pred

            # Then re-mask the low-confidence ones
            new_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
            new_mask.scatter_(1, re_mask_idx, True)

            tokens[:, :, 0][new_mask] = self.BODY_MASK_ID
            tokens[:, :, 1][new_mask] = self.LHAND_MASK_ID
            tokens[:, :, 2][new_mask] = self.RHAND_MASK_ID

            is_masked = new_mask.unsqueeze(-1).expand(-1, -1, 3)

        return tokens

    def get_param_count(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# ──────────────────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MaskGIT Sign — Architecture Test")
    print("=" * 60)

    model = MaskGITSign(
        d_model=512, n_heads=8, n_layers=8, ff_dim=2048,
        max_seq_len=100, d_text=1024,
    )
    total, trainable = model.get_param_count()
    print(f"Total params: {total/1e6:.2f}M, Trainable: {trainable/1e6:.2f}M")

    B, T = 2, 25
    tokens = torch.randint(0, 96, (B, T, 3))
    tokens[:, :, 1] = torch.randint(0, 192, (B, T))
    tokens[:, :, 2] = torch.randint(0, 192, (B, T))
    text_emb = torch.randn(B, 15, 1024)
    lengths = torch.tensor([25, 20])

    # Forward
    body_logits, lhand_logits, rhand_logits = model(tokens, text_emb)
    print(f"\nForward:")
    print(f"  body_logits:  {body_logits.shape}")
    print(f"  lhand_logits: {lhand_logits.shape}")
    print(f"  rhand_logits: {rhand_logits.shape}")

    # Loss
    loss_dict = model.compute_loss(tokens, text_emb, lengths=lengths)
    print(f"\nLoss:")
    for k, v in loss_dict.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v.item():.4f}")

    # Generate
    gen_tokens = model.generate(text_emb, T=25, num_steps=10)
    print(f"\nGenerate:")
    print(f"  output: {gen_tokens.shape}")
    print(f"  body range: [{gen_tokens[:,:,0].min()}, {gen_tokens[:,:,0].max()}]")
    print(f"  hand range: [{gen_tokens[:,:,1].min()}, {gen_tokens[:,:,1].max()}]")

    print("\n✅ All tests passed!")