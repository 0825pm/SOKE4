"""
HoT-QFormer AE — Pure Autoencoder.
encode() → (B, N, D) single tensor.
NO imports from lightning_module or hot_qformer_vae.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath


# =============================================================================
# Basic blocks
# =============================================================================

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q_in, k_in, v_in):
        B, Nq, C = q_in.shape; Nkv = k_in.shape[1]; H = self.num_heads; d = self.head_dim
        q = self.q_proj(q_in).reshape(B, Nq, H, d).permute(0, 2, 1, 3)
        k = self.k_proj(k_in).reshape(B, Nkv, H, d).permute(0, 2, 1, 3)
        v = self.v_proj(v_in).reshape(B, Nkv, H, d).permute(0, 2, 1, 3)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, Nq, C)
        return self.proj_drop(self.proj(x))


# =============================================================================
# Q-Former
# =============================================================================

class QFormerLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = Attention(dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm_cross_q = nn.LayerNorm(dim)
        self.norm_cross_kv = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm_ffn = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, queries, source):
        queries = queries + self.drop_path(self.self_attn(self.norm_self(queries)))
        queries = queries + self.drop_path(self.cross_attn(
            self.norm_cross_q(queries), self.norm_cross_kv(source), self.norm_cross_kv(source)))
        queries = queries + self.drop_path(self.mlp(self.norm_ffn(queries)))
        return queries


class QFormer(nn.Module):
    def __init__(self, num_queries=32, dim=256, num_heads=8, depth=4,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        self.query_pos = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.query_pos, std=0.02)
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.layers = nn.ModuleList([
            QFormerLayer(dim, num_heads, mlp_ratio, qkv_bias=qkv_bias,
                        drop=drop, attn_drop=attn_drop, drop_path=dpr[i])
            for i in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, source):
        B = source.shape[0]
        q = self.query_tokens.expand(B, -1, -1) + self.query_pos.expand(B, -1, -1)
        for layer in self.layers:
            q = layer(q, source)
        return self.norm(q)


# =============================================================================
# TRA
# =============================================================================

class TokenRecoveringAttention(nn.Module):
    def __init__(self, max_seq_len, dim, num_heads=8, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.recovery_tokens = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.recovery_tokens, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.cross_attn = CrossAttention(dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, dim * 4)

    def forward(self, latent, target_length):
        B = latent.shape[0]
        rec = self.recovery_tokens[:, :target_length].expand(B, -1, -1) + \
              self.pos_embed[:, :target_length].expand(B, -1, -1)
        rec = rec + self.cross_attn(self.norm_q(rec), self.norm_kv(latent), self.norm_kv(latent))
        return rec + self.mlp(self.norm_ffn(rec))


# =============================================================================
# ST-Transformer
# =============================================================================

class STBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class SpatialTemporalTransformer(nn.Module):
    def __init__(self, depth, dim, num_heads, mlp_ratio=4., drop=0., attn_drop=0.,
                 drop_path_rate=0., max_seq_len=400):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            STBlock(dim, num_heads, mlp_ratio, drop=drop, attn_drop=attn_drop, drop_path=dpr[i])
            for i in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + self.pos_embed[:, :x.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# =============================================================================
# HoT-QFormer AE
# =============================================================================

class HoTQFormerAutoEncoder(nn.Module):
    def __init__(self, motion_dim=133, embed_dim=256, num_queries=32,
                 enc_depth=4, enc_num_heads=8, qformer_depth=4, qformer_num_heads=8,
                 dec_depth=4, dec_num_heads=8, max_seq_len=400,
                 mlp_ratio=4., drop_rate=0.1, attn_drop_rate=0., drop_path_rate=0.1):
        super().__init__()
        self.motion_dim = motion_dim
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.max_seq_len = max_seq_len

        # Encoder
        self.enc_proj = nn.Sequential(
            nn.Linear(motion_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(drop_rate))
        self.encoder_transformer = SpatialTemporalTransformer(
            enc_depth, embed_dim, enc_num_heads, mlp_ratio, drop_rate, attn_drop_rate, drop_path_rate, max_seq_len)
        self.qformer = QFormer(
            num_queries, embed_dim, qformer_num_heads, qformer_depth,
            mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=drop_path_rate)
        self.latent_norm = nn.LayerNorm(embed_dim)

        # Decoder
        self.decoder_transformer = SpatialTemporalTransformer(
            dec_depth, embed_dim, dec_num_heads, mlp_ratio, drop_rate, attn_drop_rate, drop_path_rate, num_queries)
        self.tra = TokenRecoveringAttention(max_seq_len, embed_dim, dec_num_heads, attn_drop=attn_drop_rate)
        self.post_tra_transformer = SpatialTemporalTransformer(
            2, embed_dim, dec_num_heads, mlp_ratio, drop_rate, attn_drop_rate, drop_path_rate, max_seq_len)
        self.dec_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, motion_dim))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0); nn.init.constant_(m.weight, 1.0)

    def encode(self, motion, lengths=None):
        x = self.enc_proj(motion)
        x = self.encoder_transformer(x)
        x = self.qformer(x)
        return self.latent_norm(x)

    def decode(self, latent, target_length):
        x = self.decoder_transformer(latent)
        x = self.tra(x, target_length)
        x = self.post_tra_transformer(x)
        return self.dec_proj(x)

    def forward(self, motion, lengths=None):
        T = motion.shape[1]
        latent = self.encode(motion, lengths)
        motion_out = self.decode(latent, T)
        return {'motion_out': motion_out, 'latent': latent}


# =============================================================================
# AE Loss
# =============================================================================

class HoTQFormerLoss(nn.Module):
    def __init__(self, lambda_rec=1.0, lambda_vel=0.5, lambda_latent=0.0, recons_loss='l1_smooth'):
        super().__init__()
        self.lambda_rec = lambda_rec
        self.lambda_vel = lambda_vel
        self.lambda_latent = lambda_latent

    def forward(self, pred, target, latent=None, lengths=None, **kwargs):
        losses = {}
        B, T, D = pred.shape

        if lengths is not None:
            mask = torch.zeros(B, T, device=pred.device, dtype=torch.bool)
            for i, L in enumerate(lengths): mask[i, :L] = True
            m = mask.unsqueeze(-1); n = m.sum() * D
            losses['rec_loss'] = F.smooth_l1_loss(pred * m, target * m, reduction='sum') / n.clamp(1)
        else:
            losses['rec_loss'] = F.smooth_l1_loss(pred, target)

        losses['vel_loss'] = torch.tensor(0., device=pred.device)
        if self.lambda_vel > 0:
            pv, tv = pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1]
            if lengths is not None:
                vm = torch.zeros(B, T - 1, device=pred.device, dtype=torch.bool)
                for i, L in enumerate(lengths): vm[i, :max(0, L - 1)] = True
                vm = vm.unsqueeze(-1); nv = vm.sum() * D
                losses['vel_loss'] = F.smooth_l1_loss(pv * vm, tv * vm, reduction='sum') / nv.clamp(1)
            else:
                losses['vel_loss'] = F.smooth_l1_loss(pv, tv)

        losses['latent_loss'] = torch.tensor(0., device=pred.device)
        if self.lambda_latent > 0 and latent is not None:
            losses['latent_loss'] = latent.pow(2).mean()

        losses['loss'] = (self.lambda_rec * losses['rec_loss'] +
                          self.lambda_vel * losses['vel_loss'] +
                          self.lambda_latent * losses['latent_loss'])
        return losses