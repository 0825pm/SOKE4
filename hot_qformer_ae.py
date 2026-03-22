"""
HoT-QFormer Autoencoder for Sign Language Motion

Architecture (Hourglass with Q-Former bottleneck):
  Encoder: SMPL-X (T, 133) → Linear → ST-Transformer → Q-Former → (N, D) latent
  Decoder: (N, D) latent → ST-Transformer → TRA → Linear → (T, 133) reconstruction

Key design:
  - Q-Former replaces HoT's TPC (Token Pruning Cluster) as the compression mechanism
  - TRA (Token Recovering Attention) from HoT is kept for decompression
  - Continuous latent space (no VQ-VAE / discrete tokenization)
  - Compatible with SOKE's H2SDataModule dataloader
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from timm.models.layers import DropPath


# =============================================================================
# Basic building blocks (adapted from HoT)
# =============================================================================

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    """Cross-attention: queries attend to key-value pairs from another sequence.
    Used in both Q-Former and TRA."""
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.linear_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.linear_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.linear_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query, key, value):
        """
        Args:
            query: (B, N_q, C) - the queries
            key:   (B, N_kv, C) - keys from source sequence
            value: (B, N_kv, C) - values from source sequence
        Returns:
            (B, N_q, C)
        """
        B, N_q, C = query.shape
        N_kv = key.shape[1]
        
        q = self.linear_q(query).reshape(B, N_q, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.linear_k(key).reshape(B, N_kv, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.linear_v(value).reshape(B, N_kv, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N_q, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerBlock(nn.Module):
    """Standard transformer block with self-attention + FFN."""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# =============================================================================
# Q-Former: Replaces TPC as the compression bottleneck
# =============================================================================

class QFormerLayer(nn.Module):
    """Single Q-Former layer: self-attention among queries, then cross-attention to source."""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        # Self-attention among queries
        self.norm_self = norm_layer(dim)
        self.self_attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                   qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        
        # Cross-attention: queries attend to source (motion tokens)
        self.norm_cross_q = norm_layer(dim)
        self.norm_cross_kv = norm_layer(dim)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                         qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        
        # FFN
        self.norm_ffn = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=act_layer, drop=drop)
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, queries, source):
        """
        Args:
            queries: (B, N, D) - learnable query tokens
            source:  (B, T, D) - motion tokens from ST-Transformer
        Returns:
            queries: (B, N, D) - updated queries
        """
        # Self-attention among queries
        queries = queries + self.drop_path(self.self_attn(self.norm_self(queries)))
        
        # Cross-attention: queries attend to source
        q_norm = self.norm_cross_q(queries)
        kv_norm = self.norm_cross_kv(source)
        queries = queries + self.drop_path(self.cross_attn(q_norm, kv_norm, kv_norm))
        
        # FFN
        queries = queries + self.drop_path(self.mlp(self.norm_ffn(queries)))
        
        return queries


class QFormer(nn.Module):
    """Q-Former module: compresses variable-length sequence to fixed-length latent.
    
    Replaces HoT's TPC (Token Pruning Cluster).
    N learnable queries cross-attend to T motion tokens → output (N, D).
    """
    def __init__(self, num_queries=32, dim=256, num_heads=8, depth=4,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.num_queries = num_queries
        
        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        
        # Learnable position embeddings for queries
        self.query_pos = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.query_pos, std=0.02)
        
        # Q-Former layers
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.layers = nn.ModuleList([
            QFormerLayer(
                dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop, drop_path=dpr[i])
            for i in range(depth)
        ])
        
        self.norm = nn.LayerNorm(dim)

    def forward(self, source):
        """
        Args:
            source: (B, T, D) - variable-length motion tokens
        Returns:
            queries: (B, N, D) - fixed-length latent representation
        """
        B = source.shape[0]
        queries = self.query_tokens.expand(B, -1, -1) + self.query_pos.expand(B, -1, -1)
        
        for layer in self.layers:
            queries = layer(queries, source)
        
        queries = self.norm(queries)
        return queries


# =============================================================================
# TRA: Token Recovering Attention (from HoT, for decompression)
# =============================================================================

class TokenRecoveringAttention(nn.Module):
    """Recovers full-length sequence from compressed latent using cross-attention.
    
    Adapted from HoT's Cross_Attention recovery mechanism.
    Uses learnable position-aware tokens that cross-attend to the latent.
    """
    def __init__(self, max_seq_len, dim, num_heads=8, qkv_bias=True, qk_scale=None,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.max_seq_len = max_seq_len
        
        # Learnable recovery tokens — initialized for max length, sliced at runtime
        self.recovery_tokens = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.recovery_tokens, std=0.02)
        
        # Positional embedding for target length
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # Cross-attention: recovery tokens attend to latent
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                         qk_scale=qk_scale, attn_drop=attn_drop,
                                         proj_drop=proj_drop)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        
        # Post-recovery FFN
        self.norm_ffn = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=dim * 4)

    def forward(self, latent, target_length):
        """
        Args:
            latent:        (B, N, D) - compressed latent from Q-Former
            target_length: int - target sequence length T to recover
        Returns:
            recovered: (B, T, D) - full-length sequence
        """
        B = latent.shape[0]
        assert target_length <= self.max_seq_len, \
            f"target_length {target_length} exceeds max_seq_len {self.max_seq_len}"
        
        # Slice recovery tokens and position embeddings to target length
        rec_tokens = self.recovery_tokens[:, :target_length, :].expand(B, -1, -1)
        pos = self.pos_embed[:, :target_length, :].expand(B, -1, -1)
        rec_tokens = rec_tokens + pos
        
        # Cross-attention: recovery tokens query the latent
        q_norm = self.norm_q(rec_tokens)
        kv_norm = self.norm_kv(latent)
        recovered = rec_tokens + self.cross_attn(q_norm, kv_norm, kv_norm)
        
        # FFN
        recovered = recovered + self.mlp(self.norm_ffn(recovered))
        
        return recovered


# =============================================================================
# Spatial-Temporal Transformer (adapted from HoT's MixSTE structure)
# =============================================================================

class SpatialTemporalTransformer(nn.Module):
    """Processes motion sequences with alternating spatial and temporal attention.
    
    For sign language SMPL-X input, "spatial" means attention across body-part 
    feature groups, and "temporal" means attention across time frames.
    
    Simplified from HoT's MixSTE: since SMPL-X input is already a flat 133-dim
    vector (not per-joint), we use temporal-only transformer blocks.
    The spatial structure can be added later with body-part grouping.
    """
    def __init__(self, depth, dim, num_heads, mlp_ratio=4., 
                 qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., 
                 drop_path_rate=0.2, max_seq_len=400):
        super().__init__()
        self.depth = depth
        
        # Temporal position embedding
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
        
        self.pos_drop = nn.Dropout(p=drop)
        
        # Transformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop, drop_path=dpr[i])
            for i in range(depth)
        ])
        
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        Args:
            x: (B, T, D) where T can be variable (full-length or compressed)
        Returns:
            x: (B, T, D)
        """
        T = x.shape[1]
        x = x + self.temporal_pos_embed[:, :T, :]
        x = self.pos_drop(x)
        
        for blk in self.blocks:
            x = blk(x)
        
        x = self.norm(x)
        return x


# =============================================================================
# Main: HoT-QFormer Autoencoder
# =============================================================================

class HoTQFormerAutoEncoder(nn.Module):
    """
    Hourglass autoencoder with Q-Former bottleneck for sign language motion.
    
    Encoder path:
        SMPL-X (B, T, 133) → projection (B, T, D) → ST-Transformer → Q-Former → (B, N, D)
    
    Decoder path:
        (B, N, D) → ST-Transformer → TRA → (B, T, D) → projection → (B, T, 133)
    
    Training:
        Reconstruction loss (L1 smooth) on SMPL-X parameters.
        Optionally, velocity loss for temporal smoothness.
    """
    def __init__(
        self,
        motion_dim: int = 133,        # SMPL-X param dim (after SOKE lower-body filtering)
        embed_dim: int = 256,          # transformer hidden dimension
        num_queries: int = 32,         # Q-Former query count (bottleneck size)
        
        # Encoder ST-Transformer
        enc_depth: int = 4,            # encoder transformer depth (before Q-Former)
        enc_num_heads: int = 8,
        
        # Q-Former
        qformer_depth: int = 4,        # Q-Former layer count
        qformer_num_heads: int = 8,
        
        # Decoder ST-Transformer  
        dec_depth: int = 4,            # decoder transformer depth (after TRA)
        dec_num_heads: int = 8,
        
        # General
        max_seq_len: int = 400,        # max motion length (from SOKE config)
        mlp_ratio: float = 4.,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        
        self.motion_dim = motion_dim
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.max_seq_len = max_seq_len
        
        # ---- Encoder ----
        # Input projection: SMPL-X params → embedding space
        self.enc_proj = nn.Sequential(
            nn.Linear(motion_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
        )
        
        # Encoder ST-Transformer (operates on full-length T)
        self.encoder_transformer = SpatialTemporalTransformer(
            depth=enc_depth, dim=embed_dim, num_heads=enc_num_heads,
            mlp_ratio=mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path_rate=drop_path_rate, max_seq_len=max_seq_len,
        )
        
        # Q-Former bottleneck (replaces TPC)
        self.qformer = QFormer(
            num_queries=num_queries, dim=embed_dim, num_heads=qformer_num_heads,
            depth=qformer_depth, mlp_ratio=mlp_ratio,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=drop_path_rate,
        )
        
        # ---- Latent space ----
        # Optional: latent normalization
        self.latent_norm = nn.LayerNorm(embed_dim)
        
        # ---- Decoder ----
        # Decoder ST-Transformer (operates on compressed N tokens)
        self.decoder_transformer = SpatialTemporalTransformer(
            depth=dec_depth, dim=embed_dim, num_heads=dec_num_heads,
            mlp_ratio=mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path_rate=drop_path_rate, max_seq_len=num_queries,  # max = N queries
        )
        
        # TRA: Token Recovering Attention (kept from HoT)
        self.tra = TokenRecoveringAttention(
            max_seq_len=max_seq_len, dim=embed_dim, num_heads=dec_num_heads,
            attn_drop=attn_drop_rate,
        )
        
        # Post-TRA transformer (refine recovered sequence)
        self.post_tra_transformer = SpatialTemporalTransformer(
            depth=2, dim=embed_dim, num_heads=dec_num_heads,
            mlp_ratio=mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path_rate=drop_path_rate, max_seq_len=max_seq_len,
        )
        
        # Output projection: embedding space → SMPL-X params
        self.dec_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, motion_dim),
        )
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def encode(self, motion, lengths=None):
        """
        Encode variable-length motion to fixed-length latent.
        
        Args:
            motion:  (B, T, 133) - SMPL-X motion (padded to max length in batch)
            lengths: list[int] - actual lengths per sample (for masking if needed)
        Returns:
            latent:  (B, N, D) - fixed-length latent representation
        """
        # Project to embedding space
        x = self.enc_proj(motion)  # (B, T, D)
        
        # Encoder transformer
        x = self.encoder_transformer(x)  # (B, T, D)
        
        # Q-Former compression: (B, T, D) → (B, N, D)
        latent = self.qformer(x)  # (B, N, D)
        
        latent = self.latent_norm(latent)
        
        return latent

    def decode(self, latent, target_length):
        """
        Decode fixed-length latent to variable-length motion.
        
        Args:
            latent:        (B, N, D) - compressed latent
            target_length: int - target sequence length T
        Returns:
            motion_out: (B, T, 133) - reconstructed SMPL-X motion
        """
        # Decoder transformer on compressed tokens
        x = self.decoder_transformer(latent)  # (B, N, D)
        
        # TRA recovery: (B, N, D) → (B, T, D)
        x = self.tra(x, target_length)  # (B, T, D)
        
        # Post-TRA refinement
        x = self.post_tra_transformer(x)  # (B, T, D)
        
        # Project back to motion space
        motion_out = self.dec_proj(x)  # (B, T, 133)
        
        return motion_out

    def forward(self, motion, lengths=None):
        """
        Full autoencoder forward pass.
        
        Args:
            motion:  (B, T, 133) - input motion (padded)
            lengths: list[int] - actual lengths per sample
        Returns:
            dict with:
                'motion_out': (B, T, 133) - reconstructed motion
                'latent':     (B, N, D)   - bottleneck latent
        """
        T = motion.shape[1]
        
        # Encode
        latent = self.encode(motion, lengths)  # (B, N, D)
        
        # Decode (use input length as target — GT length for POC)
        motion_out = self.decode(latent, T)  # (B, T, 133)
        
        return {
            'motion_out': motion_out,
            'latent': latent,
        }


# =============================================================================
# Loss functions
# =============================================================================

class HoTQFormerLoss(nn.Module):
    """Reconstruction loss for the autoencoder.
    
    Combines:
      - L1 smooth loss on SMPL-X parameters
      - Velocity loss for temporal smoothness
      - Optional: latent regularization
    """
    def __init__(self, lambda_rec=1.0, lambda_vel=0.5, lambda_latent=0.0,
                 recons_loss='l1_smooth'):
        super().__init__()
        self.lambda_rec = lambda_rec
        self.lambda_vel = lambda_vel
        self.lambda_latent = lambda_latent
        self.recons_loss = recons_loss

    def _reconstruction_loss(self, pred, target, mask=None):
        if self.recons_loss == 'l1_smooth':
            loss = F.smooth_l1_loss(pred, target, reduction='none')
        elif self.recons_loss == 'l1':
            loss = F.l1_loss(pred, target, reduction='none')
        elif self.recons_loss == 'l2':
            loss = F.mse_loss(pred, target, reduction='none')
        else:
            raise ValueError(f"Unknown recons_loss: {self.recons_loss}")
        
        if mask is not None:
            # mask: (B, T) — True for valid frames
            loss = loss * mask.unsqueeze(-1)
            loss = loss.sum() / (mask.sum() * pred.shape[-1] + 1e-8)
        else:
            loss = loss.mean()
        
        return loss

    def _velocity_loss(self, pred, target, mask=None):
        """Penalize differences in frame-to-frame velocity."""
        pred_vel = pred[:, 1:] - pred[:, :-1]
        target_vel = target[:, 1:] - target[:, :-1]
        
        if mask is not None:
            vel_mask = mask[:, 1:] & mask[:, :-1]
            loss = F.smooth_l1_loss(pred_vel, target_vel, reduction='none')
            loss = loss * vel_mask.unsqueeze(-1)
            loss = loss.sum() / (vel_mask.sum() * pred.shape[-1] + 1e-8)
        else:
            loss = F.smooth_l1_loss(pred_vel, target_vel)
        
        return loss

    def forward(self, pred, target, latent=None, lengths=None):
        """
        Args:
            pred:    (B, T, 133) - reconstructed motion
            target:  (B, T, 133) - ground truth motion
            latent:  (B, N, D) - latent for optional regularization
            lengths: list[int] - actual lengths for masking
        Returns:
            dict with individual and total loss
        """
        # Build mask from lengths
        mask = None
        if lengths is not None:
            B, T = target.shape[:2]
            mask = torch.arange(T, device=target.device).unsqueeze(0).expand(B, -1)
            mask = mask < torch.tensor(lengths, device=target.device).unsqueeze(1)
        
        # Reconstruction loss
        loss_rec = self._reconstruction_loss(pred, target, mask)
        
        # Velocity loss
        loss_vel = self._velocity_loss(pred, target, mask)
        
        # Latent regularization (optional, L2 on latent to prevent explosion)
        loss_latent = torch.tensor(0.0, device=target.device)
        if self.lambda_latent > 0 and latent is not None:
            loss_latent = (latent ** 2).mean()
        
        # Total
        total = (self.lambda_rec * loss_rec + 
                 self.lambda_vel * loss_vel + 
                 self.lambda_latent * loss_latent)
        
        return {
            'loss': total,
            'loss_rec': loss_rec,
            'loss_vel': loss_vel,
            'loss_latent': loss_latent,
        }


# =============================================================================
# Quick test
# =============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Config matching SOKE defaults
    model = HoTQFormerAutoEncoder(
        motion_dim=133,
        embed_dim=256,
        num_queries=32,
        enc_depth=4,
        qformer_depth=4,
        dec_depth=4,
        max_seq_len=400,
    ).to(device)
    
    loss_fn = HoTQFormerLoss(lambda_rec=1.0, lambda_vel=0.5)
    
    # Simulate SOKE dataloader batch
    B, T = 4, 80
    motion = torch.randn(B, T, 133).to(device)
    lengths = [80, 64, 72, 56]
    
    # Forward pass
    out = model(motion, lengths)
    print(f"Input:  {motion.shape}")
    print(f"Latent: {out['latent'].shape}")
    print(f"Output: {out['motion_out'].shape}")
    
    # Loss
    losses = loss_fn(out['motion_out'], motion, out['latent'], lengths)
    print(f"\nLosses:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")
    
    # Parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable params: {n_params:,} ({n_params/1e6:.1f}M)")
    
    # Encode / Decode separately (simulating LLM pipeline)
    latent = model.encode(motion, lengths)
    recon = model.decode(latent, target_length=T)
    print(f"\nEncode→Decode: {motion.shape} → {latent.shape} → {recon.shape}")
