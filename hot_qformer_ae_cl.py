"""
HoT-QFormer Autoencoder + Text Contrastive Learning

Extends the original HoT-QFormer AE with:
  - Frozen mBart text encoder integration
  - Contrastive projection heads (pose latent ↔ text embedding)
  - InfoNCE loss for text-motion alignment in latent space
  
Architecture:
  Encoder: SMPL-X (B, T, 133) → Linear → ST-Transformer → Q-Former → (B, N, D) latent
  Decoder: (B, N, D) latent → ST-Transformer → TRA → Linear → (B, T, 133)
  
  Text:    text → mBart(frozen) → mean_pool → proj → (B, proj_dim)
  Pose:    latent (B, N, D) → mean_pool → proj → (B, proj_dim)
  Contrastive: InfoNCE(text_proj, pose_proj)

Training loss:
  L = λ_rec * recon + λ_vel * velocity + λ_cl * contrastive + λ_latent * latent_reg

Designed for:
  - SOKE's H2SDataModule (how2sign + csl-daily + phoenix-2014t)
  - SMPL-X 133-dim representation
  - Warm-start from existing AE checkpoint, then fine-tune with CL
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from timm.models.layers import DropPath


# =============================================================================
# Basic building blocks (unchanged from original)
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
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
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
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q, k, v):
        B, Nq, C = q.shape
        Nk = k.shape[1]
        q = self.q_proj(q).reshape(B, Nq, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k_proj(k).reshape(B, Nk, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v_proj(v).reshape(B, Nk, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, Nq, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False,
                 qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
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
# Q-Former components (unchanged)
# =============================================================================

class QFormerLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm_self = norm_layer(dim)
        self.self_attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                   qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.norm_cross_q = norm_layer(dim)
        self.norm_cross_kv = norm_layer(dim)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                         qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.norm_ffn = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=act_layer, drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, queries, source):
        queries = queries + self.drop_path(self.self_attn(self.norm_self(queries)))
        q_norm = self.norm_cross_q(queries)
        kv_norm = self.norm_cross_kv(source)
        queries = queries + self.drop_path(self.cross_attn(q_norm, kv_norm, kv_norm))
        queries = queries + self.drop_path(self.mlp(self.norm_ffn(queries)))
        return queries


class QFormer(nn.Module):
    def __init__(self, num_queries=32, dim=256, num_heads=8, depth=4,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.num_queries = num_queries
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        self.query_pos = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.query_pos, std=0.02)
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.layers = nn.ModuleList([
            QFormerLayer(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop, attn_drop=attn_drop, drop_path=dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, source):
        B = source.shape[0]
        queries = self.query_tokens.expand(B, -1, -1) + self.query_pos.expand(B, -1, -1)
        for layer in self.layers:
            queries = layer(queries, source)
        return self.norm(queries)


# =============================================================================
# TRA: Token Recovering Attention (unchanged)
# =============================================================================

class TokenRecoveringAttention(nn.Module):
    def __init__(self, max_seq_len, dim, num_heads=8, qkv_bias=True, qk_scale=None,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.recovery_tokens = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.recovery_tokens, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                         qk_scale=qk_scale, attn_drop=attn_drop,
                                         proj_drop=proj_drop)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=dim * 4)

    def forward(self, latent, target_length):
        B = latent.shape[0]
        assert target_length <= self.max_seq_len
        rec_tokens = self.recovery_tokens[:, :target_length, :].expand(B, -1, -1)
        pos = self.pos_embed[:, :target_length, :].expand(B, -1, -1)
        rec_tokens = rec_tokens + pos
        q_norm = self.norm_q(rec_tokens)
        kv_norm = self.norm_kv(latent)
        recovered = rec_tokens + self.cross_attn(q_norm, kv_norm, kv_norm)
        recovered = recovered + self.mlp(self.norm_ffn(recovered))
        return recovered


# =============================================================================
# Spatial-Temporal Transformer (unchanged)
# =============================================================================

class SpatialTemporalTransformer(nn.Module):
    def __init__(self, depth, dim, num_heads, mlp_ratio=4.,
                 qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path_rate=0.2, max_seq_len=400):
        super().__init__()
        self.depth = depth
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(p=drop)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                             qkv_bias=qkv_bias, qk_scale=qk_scale,
                             drop=drop, attn_drop=attn_drop, drop_path=dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        T = x.shape[1]
        x = x + self.temporal_pos_embed[:, :T, :]
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# =============================================================================
# NEW: Contrastive Projection Head
# =============================================================================

class ProjectionHead(nn.Module):
    """MLP projection head for contrastive learning.
    Maps pooled representations to a shared embedding space.
    """
    def __init__(self, input_dim, proj_dim=512, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or input_dim * 2
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# Main: HoT-QFormer Autoencoder with Contrastive Learning
# =============================================================================

class HoTQFormerAE_CL(nn.Module):
    """
    HoT-QFormer Autoencoder + Text Contrastive Learning.
    
    Encoder path:
        SMPL-X (B, T, 133) → proj → ST-Transformer → Q-Former → (B, N, D) latent
    
    Decoder path:
        (B, N, D) → ST-Transformer → TRA → post-TRA → proj → (B, T, 133)
    
    Contrastive path:
        pose_latent (B, N, D) → mean_pool → pose_proj_head → (B, proj_dim)
        text_emb (B, S, text_dim) → mean_pool → text_proj_head → (B, proj_dim)
        InfoNCE loss to align
    
    Training:
        L = λ_rec * recon + λ_vel * velocity + λ_cl * contrastive
    """
    def __init__(
        self,
        # Motion AE params (same as original)
        motion_dim: int = 133,
        embed_dim: int = 256,
        num_queries: int = 32,
        enc_depth: int = 4,
        enc_num_heads: int = 8,
        qformer_depth: int = 4,
        qformer_num_heads: int = 8,
        dec_depth: int = 4,
        dec_num_heads: int = 8,
        max_seq_len: int = 400,
        mlp_ratio: float = 4.,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.1,
        # Contrastive params (NEW)
        text_dim: int = 1024,       # mBart hidden size
        proj_dim: int = 512,        # shared contrastive space
        cl_temperature: float = 0.07,
    ):
        super().__init__()
        
        self.motion_dim = motion_dim
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.max_seq_len = max_seq_len
        self.cl_temperature = cl_temperature
        
        # ---- Encoder (same as original) ----
        self.enc_proj = nn.Sequential(
            nn.Linear(motion_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
        )
        self.encoder_transformer = SpatialTemporalTransformer(
            depth=enc_depth, dim=embed_dim, num_heads=enc_num_heads,
            mlp_ratio=mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path_rate=drop_path_rate, max_seq_len=max_seq_len,
        )
        self.qformer = QFormer(
            num_queries=num_queries, dim=embed_dim, num_heads=qformer_num_heads,
            depth=qformer_depth, mlp_ratio=mlp_ratio,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=drop_path_rate,
        )
        self.latent_norm = nn.LayerNorm(embed_dim)
        
        # ---- Decoder (same as original) ----
        self.decoder_transformer = SpatialTemporalTransformer(
            depth=dec_depth, dim=embed_dim, num_heads=dec_num_heads,
            mlp_ratio=mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path_rate=drop_path_rate, max_seq_len=num_queries,
        )
        self.tra = TokenRecoveringAttention(
            max_seq_len=max_seq_len, dim=embed_dim, num_heads=dec_num_heads,
            attn_drop=attn_drop_rate,
        )
        self.post_tra_transformer = SpatialTemporalTransformer(
            depth=2, dim=embed_dim, num_heads=dec_num_heads,
            mlp_ratio=mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate,
            drop_path_rate=drop_path_rate, max_seq_len=max_seq_len,
        )
        self.dec_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, motion_dim),
        )
        
        # ---- NEW: Contrastive projection heads ----
        self.pose_proj_head = ProjectionHead(embed_dim, proj_dim)
        self.text_proj_head = ProjectionHead(text_dim, proj_dim)
        
        # Learnable temperature (CLIP-style)
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / cl_temperature))
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # ----- Encoder / Decoder (unchanged logic) -----

    def encode(self, motion, lengths=None):
        """(B, T, 133) → (B, N, D)"""
        x = self.enc_proj(motion)
        x = self.encoder_transformer(x)
        latent = self.qformer(x)
        latent = self.latent_norm(latent)
        return latent

    def decode(self, latent, target_length):
        """(B, N, D) → (B, T, 133)"""
        x = self.decoder_transformer(latent)
        x = self.tra(x, target_length)
        x = self.post_tra_transformer(x)
        motion_out = self.dec_proj(x)
        return motion_out

    # ----- NEW: Contrastive embeddings -----

    def get_pose_embedding(self, latent):
        """Pose latent (B, N, D) → contrastive embedding (B, proj_dim).
        Mean-pool over N query tokens, then project."""
        pooled = latent.mean(dim=1)  # (B, D)
        return F.normalize(self.pose_proj_head(pooled), dim=-1)

    def get_text_embedding(self, text_features):
        """Text features (B, S, text_dim) → contrastive embedding (B, proj_dim).
        Mean-pool over S tokens, then project."""
        pooled = text_features.mean(dim=1)  # (B, text_dim)
        return F.normalize(self.text_proj_head(pooled), dim=-1)

    def contrastive_loss(self, pose_emb, text_emb):
        """Symmetric InfoNCE (CLIP-style).
        
        Args:
            pose_emb: (B, proj_dim) L2-normalized
            text_emb: (B, proj_dim) L2-normalized
        Returns:
            loss: scalar
        """
        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        
        # (B, B) similarity matrix
        logits_per_pose = logit_scale * (pose_emb @ text_emb.t())
        logits_per_text = logits_per_pose.t()
        
        labels = torch.arange(pose_emb.shape[0], device=pose_emb.device)
        
        loss_p2t = F.cross_entropy(logits_per_pose, labels)
        loss_t2p = F.cross_entropy(logits_per_text, labels)
        
        return (loss_p2t + loss_t2p) / 2

    # ----- Forward -----

    def forward(self, motion, lengths=None, text_features=None):
        """
        Full forward pass.
        
        Args:
            motion:        (B, T, 133) padded SMPL-X
            lengths:       list[int] actual lengths
            text_features: (B, S, text_dim) mBart encoder output (optional)
                           If None, contrastive loss is skipped (pure AE mode)
        Returns:
            dict with motion_out, latent, and optionally contrastive embeddings
        """
        T = motion.shape[1]
        
        # Encode
        latent = self.encode(motion, lengths)  # (B, N, D)
        
        # Decode
        motion_out = self.decode(latent, T)  # (B, T, 133)
        
        result = {
            'motion_out': motion_out,
            'latent': latent,
        }
        
        # Contrastive embeddings (if text provided)
        if text_features is not None:
            pose_emb = self.get_pose_embedding(latent)      # (B, proj_dim)
            text_emb = self.get_text_embedding(text_features)  # (B, proj_dim)
            result['pose_emb'] = pose_emb
            result['text_emb'] = text_emb
            result['cl_loss'] = self.contrastive_loss(pose_emb, text_emb)
        
        return result


# =============================================================================
# Loss (extended with contrastive)
# =============================================================================

class HoTQFormerCLLoss(nn.Module):
    """Combined AE reconstruction + contrastive loss."""
    
    def __init__(self, lambda_rec=1.0, lambda_vel=0.5, lambda_cl=0.1,
                 lambda_latent=0.0, recons_loss='l1_smooth'):
        super().__init__()
        self.lambda_rec = lambda_rec
        self.lambda_vel = lambda_vel
        self.lambda_cl = lambda_cl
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
            loss = loss * mask.unsqueeze(-1)
            loss = loss.sum() / (mask.sum() * pred.shape[-1] + 1e-8)
        else:
            loss = loss.mean()
        return loss

    def _velocity_loss(self, pred, target, mask=None):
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

    def forward(self, model_output, target, lengths=None):
        """
        Args:
            model_output: dict from HoTQFormerAE_CL.forward()
            target:       (B, T, 133) ground truth motion
            lengths:      list[int]
        Returns:
            dict with individual and total loss
        """
        pred = model_output['motion_out']
        latent = model_output['latent']
        
        # Build mask
        mask = None
        if lengths is not None:
            B, T = target.shape[:2]
            mask = torch.arange(T, device=target.device).unsqueeze(0).expand(B, -1)
            mask = mask < torch.tensor(lengths, device=target.device).unsqueeze(1)
        
        loss_rec = self._reconstruction_loss(pred, target, mask)
        loss_vel = self._velocity_loss(pred, target, mask)
        
        loss_latent = torch.tensor(0.0, device=target.device)
        if self.lambda_latent > 0:
            loss_latent = (latent ** 2).mean()
        
        # Contrastive loss (from model forward)
        loss_cl = model_output.get('cl_loss', torch.tensor(0.0, device=target.device))
        
        total = (self.lambda_rec * loss_rec +
                 self.lambda_vel * loss_vel +
                 self.lambda_cl * loss_cl +
                 self.lambda_latent * loss_latent)
        
        return {
            'loss': total,
            'loss_rec': loss_rec,
            'loss_vel': loss_vel,
            'loss_cl': loss_cl,
            'loss_latent': loss_latent,
        }


# =============================================================================
# Utility: Load pretrained AE weights into CL model
# =============================================================================

def load_ae_pretrained(cl_model, ae_checkpoint_path, strict=False):
    """Load weights from original HoT-QFormer AE checkpoint into CL model.
    
    The CL model has the same AE components + extra projection heads.
    This loads the AE weights and leaves projection heads randomly initialized.
    
    Args:
        cl_model: HoTQFormerAE_CL instance
        ae_checkpoint_path: path to original AE checkpoint
        strict: if False, ignore missing/unexpected keys (projection heads)
    Returns:
        load info (missing_keys, unexpected_keys)
    """
    ckpt = torch.load(ae_checkpoint_path, map_location='cpu', weights_only=False)
    
    # Handle Lightning checkpoint format
    state_dict = ckpt.get('state_dict', ckpt)
    
    # Strip "autoencoder." prefix if from Lightning module
    # and remap known key differences between original AE and CL model
    cleaned = {}
    for k, v in state_dict.items():
        new_key = k.replace('autoencoder.', '')
        # SpatialTemporalTransformer: original AE uses 'pos_embed', CL uses 'temporal_pos_embed'
        # Only rename for *_transformer.pos_embed, NOT tra.pos_embed (TRA keeps 'pos_embed')
        if new_key.endswith('_transformer.pos_embed'):
            new_key = new_key.replace('.pos_embed', '.temporal_pos_embed')
        cleaned[new_key] = v
    
    # Filter out projection head keys from checkpoint (they won't exist)
    # and load everything else
    info = cl_model.load_state_dict(cleaned, strict=strict)
    
    print(f"[load_ae_pretrained] Loaded from {ae_checkpoint_path}")
    if info.missing_keys:
        new_keys = [k for k in info.missing_keys if 'proj' in k or 'logit' in k]
        other_missing = [k for k in info.missing_keys if k not in new_keys]
        print(f"  Missing (new CL modules): {new_keys}")
        if other_missing:
            print(f"  ⚠ Missing (AE keys NOT loaded!): {other_missing}")
    if info.unexpected_keys:
        print(f"  ⚠ Unexpected (checkpoint keys not used): {info.unexpected_keys}")
    
    return info


# =============================================================================
# Quick test
# =============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = HoTQFormerAE_CL(
        motion_dim=133, embed_dim=256, num_queries=32,
        text_dim=1024, proj_dim=512,
    ).to(device)
    
    loss_fn = HoTQFormerCLLoss(lambda_rec=1.0, lambda_vel=0.5, lambda_cl=0.1)
    
    # Simulate batch
    B, T = 4, 80
    motion = torch.randn(B, T, 133).to(device)
    text_features = torch.randn(B, 20, 1024).to(device)  # mBart output
    lengths = [80, 64, 72, 56]
    
    # Forward (with text)
    out = model(motion, lengths, text_features=text_features)
    print(f"Input:    {motion.shape}")
    print(f"Latent:   {out['latent'].shape}")
    print(f"Output:   {out['motion_out'].shape}")
    print(f"Pose emb: {out['pose_emb'].shape}")
    print(f"Text emb: {out['text_emb'].shape}")
    print(f"CL loss:  {out['cl_loss'].item():.4f}")
    
    # Loss
    losses = loss_fn(out, motion, lengths)
    print(f"\nLosses:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")
    
    # Forward (without text — pure AE mode)
    out_ae = model(motion, lengths, text_features=None)
    assert 'cl_loss' not in out_ae
    print(f"\nPure AE mode works: {out_ae['motion_out'].shape}")
    
    # Param counts
    total = sum(p.numel() for p in model.parameters())
    ae_params = sum(p.numel() for p in model.parameters()
                    if not any(n in ['pose_proj_head', 'text_proj_head', 'logit_scale']
                               for n in []))
    proj_params = (sum(p.numel() for p in model.pose_proj_head.parameters()) +
                   sum(p.numel() for p in model.text_proj_head.parameters()) + 1)
    print(f"\nTotal params:      {total:,} ({total/1e6:.1f}M)")
    print(f"Projection params: {proj_params:,} ({proj_params/1e6:.2f}M)")
    print(f"Logit scale:       {model.logit_scale.exp().item():.2f}")