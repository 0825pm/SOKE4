"""
Rectified Flow: Text Embedding → Pose Latent (Original Idea)

  x_0 = Adapter(text) + noise   — text-derived init with perturbation
  x_1 = pose_latent             — GT from frozen AE
  text → cross-attention         — additional conditioning
  
Training noise prevents adapter memorization.
Inference starts from clean adapter output.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Text → Latent Adapter: (B, S, 1024) → (B, 32, 256)
# =============================================================================

class TextToLatentAdapter(nn.Module):
    """Learnable queries cross-attend to text → fixed-size latent tokens."""
    def __init__(self, num_tokens=32, latent_dim=256, text_dim=1024, depth=2, num_heads=8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_tokens, latent_dim) * 0.02)
        self.text_proj = nn.Sequential(nn.Linear(text_dim, latent_dim), nn.LayerNorm(latent_dim))
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                'norm_q': nn.LayerNorm(latent_dim),
                'norm_kv': nn.LayerNorm(latent_dim),
                'cross_attn': nn.MultiheadAttention(latent_dim, num_heads, batch_first=True),
                'norm_ff': nn.LayerNorm(latent_dim),
                'ffn': nn.Sequential(nn.Linear(latent_dim, latent_dim * 4), nn.GELU(),
                                     nn.Linear(latent_dim * 4, latent_dim)),
            }))

    def forward(self, text_feat, text_mask=None):
        B = text_feat.shape[0]
        text_h = self.text_proj(text_feat)
        q = self.queries.expand(B, -1, -1)
        key_pad = ~text_mask if text_mask is not None else None
        for layer in self.layers:
            attn_out, _ = layer['cross_attn'](layer['norm_q'](q), layer['norm_kv'](text_h),
                                               layer['norm_kv'](text_h), key_padding_mask=key_pad)
            q = q + attn_out
            q = q + layer['ffn'](layer['norm_ff'](q))
        return q


# =============================================================================
# Components
# =============================================================================

class TimestepEmbedder(nn.Module):
    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.freq_dim = freq_dim

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None] * freqs[None, :]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class FlowBlock(nn.Module):
    def __init__(self, dim, num_heads, text_dim=256, mlp_ratio=4., dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attn_qkv = nn.Linear(dim, dim * 3)
        self.self_attn_out = nn.Linear(dim, dim)

        self.norm_cross_q = nn.LayerNorm(dim)
        self.norm_cross_kv = nn.LayerNorm(text_dim)
        self.cross_q = nn.Linear(dim, dim)
        self.cross_k = nn.Linear(text_dim, dim)
        self.cross_v = nn.Linear(text_dim, dim)
        self.cross_out = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(dropout),
        )
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x, t_emb, text_feat, text_mask=None):
        B, N, D = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(t_emb).unsqueeze(1).chunk(6, dim=-1)

        h = self.norm1(x) * (1 + scale1) + shift1
        qkv = self.self_attn_qkv(h).reshape(B, N, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = self.attn_drop((q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1))
        x = x + gate1 * self.self_attn_out((attn @ v).transpose(1, 2).reshape(B, N, D))

        cq = self.cross_q(self.norm_cross_q(x))
        ckv = self.norm_cross_kv(text_feat)
        ck, cv = self.cross_k(ckv), self.cross_v(ckv)
        S = ck.shape[1]
        cq = cq.reshape(B, N, self.num_heads, D // self.num_heads).permute(0, 2, 1, 3)
        ck = ck.reshape(B, S, self.num_heads, D // self.num_heads).permute(0, 2, 1, 3)
        cv = cv.reshape(B, S, self.num_heads, D // self.num_heads).permute(0, 2, 1, 3)
        cattn = (cq @ ck.transpose(-2, -1)) * self.scale
        if text_mask is not None:
            cattn = cattn.masked_fill(~text_mask[:, None, None, :], float('-inf'))
        x = x + self.cross_out(self.attn_drop(cattn.softmax(dim=-1) @ cv).transpose(1, 2).reshape(B, N, D))

        x = x + gate2 * self.ffn(self.norm2(x) * (1 + scale2) + shift2)
        return x


# =============================================================================
# Main Model
# =============================================================================

class TextPoseFlow(nn.Module):
    """
    x_0 = Adapter(text) + σ·noise  (training)
    x_0 = Adapter(text)            (inference)
    x_1 = pose_latent
    text also conditions via cross-attention
    """
    def __init__(self, latent_dim=256, num_tokens=32, text_dim=1024,
                 adapter_depth=2, flow_depth=6, num_heads=8,
                 mlp_ratio=4., dropout=0.1, cfg_drop=0.1,
                 train_noise_scale=0.5):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_tokens = num_tokens
        self.cfg_drop = cfg_drop
        self.train_noise_scale = train_noise_scale

        # Adapter: text → x_0
        self.adapter = TextToLatentAdapter(
            num_tokens=num_tokens, latent_dim=latent_dim,
            text_dim=text_dim, depth=adapter_depth, num_heads=num_heads,
        )

        # Text projection for cross-attention
        self.text_proj = nn.Sequential(nn.Linear(text_dim, latent_dim), nn.LayerNorm(latent_dim))

        # Flow network
        self.input_proj = nn.Linear(latent_dim, latent_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, latent_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.t_embed = TimestepEmbedder(latent_dim)

        self.blocks = nn.ModuleList([
            FlowBlock(dim=latent_dim, num_heads=num_heads, text_dim=latent_dim,
                      mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(flow_depth)
        ])
        self.final_norm = nn.LayerNorm(latent_dim)
        self.final_proj = nn.Linear(latent_dim, latent_dim)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def predict_velocity(self, x_t, t, text_feat, text_mask=None):
        h = self.input_proj(x_t) + self.pos_embed
        t_emb = self.t_embed(t)
        text_h = self.text_proj(text_feat)

        if self.training and self.cfg_drop > 0:
            drop = torch.rand(h.shape[0], device=h.device) < self.cfg_drop
            if drop.any():
                text_h[drop] = 0

        for block in self.blocks:
            h = block(h, t_emb, text_h, text_mask)
        return self.final_proj(self.final_norm(h))

    def forward(self, text_feat, text_mask, pose_latent):
        """Training: x_0 = adapter(text) + noise, x_1 = pose_latent."""
        B = pose_latent.shape[0]
        x_1 = pose_latent

        x_0_clean = self.adapter(text_feat, text_mask)
        x_0 = x_0_clean + torch.randn_like(x_0_clean) * self.train_noise_scale

        t = torch.sigmoid(torch.randn(B, device=x_1.device))
        t_exp = t[:, None, None]
        x_t = (1 - t_exp) * x_0 + t_exp * x_1

        v_target = x_1 - x_0
        v_pred = self.predict_velocity(x_t, t, text_feat, text_mask)

        loss = F.mse_loss(v_pred, v_target)
        return loss, x_0_clean, v_pred, v_target

    @torch.no_grad()
    def sample(self, text_feat, text_mask=None, num_steps=10, cfg_scale=1.0):
        """Start from adapter(text), flow to pose. Deterministic."""
        B, device = text_feat.shape[0], text_feat.device
        x = self.adapter(text_feat, text_mask)  # start from text
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((B,), i * dt, device=device)
            if cfg_scale != 1.0:
                v_c = self.predict_velocity(x, t, text_feat, text_mask)
                v_u = self.predict_velocity(x, t, torch.zeros_like(text_feat), text_mask)
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = self.predict_velocity(x, t, text_feat, text_mask)
            x = x + v * dt
        return x

    @torch.no_grad()
    def sample_diverse(self, text_feat, text_mask=None, num_steps=10,
                       cfg_scale=1.0, noise_scale=0.3):
        """Start from adapter(text) + noise for diversity."""
        B, device = text_feat.shape[0], text_feat.device
        x = self.adapter(text_feat, text_mask) + torch.randn(B, self.num_tokens, self.latent_dim, device=device) * noise_scale
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((B,), i * dt, device=device)
            if cfg_scale != 1.0:
                v_c = self.predict_velocity(x, t, text_feat, text_mask)
                v_u = self.predict_velocity(x, t, torch.zeros_like(text_feat), text_mask)
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = self.predict_velocity(x, t, text_feat, text_mask)
            x = x + v * dt
        return x


if __name__ == '__main__':
    model = TextPoseFlow(latent_dim=256, num_tokens=32, text_dim=1024,
                         adapter_depth=2, flow_depth=6, num_heads=8)
    n = sum(p.numel() for p in model.parameters())
    n_a = sum(p.numel() for p in model.adapter.parameters())
    print(f"Total: {n:,} ({n/1e6:.1f}M), Adapter: {n_a:,} ({n_a/1e6:.1f}M)")

    B = 4
    text = torch.randn(B, 20, 1024)
    mask = torch.ones(B, 20, dtype=torch.bool)
    pose = torch.randn(B, 32, 256)
    loss, x0, vp, vt = model(text, mask, pose)
    print(f"Loss: {loss.item():.4f}")

    model.eval()
    print(f"Deterministic: {model.sample(text, mask, 4).shape}")
    print(f"Diverse:       {model.sample_diverse(text, mask, 4).shape}")