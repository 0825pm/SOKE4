"""
Light-T2M Denoiser adapted for Sign Language Latent Diffusion

Original: Light-T2M (AAAI 2025) denoises raw motion (B, T, 263) with CLIP text (512-dim)
Ours: Denoises HoT-QFormer latent (B, 32, 256) with mBart text (1024-dim, pooled)

Key changes from original:
  - motion_dim: 263 → 256 (AE latent dim)
  - max_motion_len: 196 → 32 (Q-Former query count, fixed length)
  - text_dim: 512 → 1024 (mBart encoder)
  - patch_size: 8 → 4 (shorter sequence needs finer patching)
  - padding_mask: effectively all-True (fixed length), but kept for compatibility

Architecture preserved:
  StageBlock = LocalModule → MixedModule → LocalModule
  MixedModule = local_conv↓ → gated text injection → bidirectional Mamba → upsample + skip
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange, repeat, reduce

from mamba_ssm import Mamba


# =============================================================================
# Embeddings (from Light-T2M)
# =============================================================================

def timestep_embedding(timesteps, dim, max_period=10000):
    """Sinusoidal timestep embedding (same as Light-T2M / DDPM)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class PositionEmbedding(nn.Module):
    """Learnable or cosine positional embedding."""
    def __init__(self, max_len, d_model, dropout=0.1, grad=False):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        if grad:
            self.pe = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)
        else:
            pe = torch.zeros(1, max_len + 1, d_model)
            position = torch.arange(0, max_len + 1).unsqueeze(1).float()
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[0, :, 0::2] = torch.sin(position * div_term)
            pe[0, :, 1::2] = torch.cos(position * div_term)
            self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, T, D), T includes time_emb token
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# =============================================================================
# Mamba Block (from Light-T2M, unchanged)
# =============================================================================

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

from torch import Tensor
from typing import Optional


class BaseMambaBlock(nn.Module):
    """Mamba block with pre/post-norm and optional fused_add_norm."""
    def __init__(self, dim, mixer_cls, norm_cls=nn.LayerNorm,
                 fused_add_norm=False, residual_in_fp32=False, pre_norm=True):
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.norm = norm_cls(dim)
        self.mixer = mixer_cls(dim)
        self.pre_norm = pre_norm
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(self.norm, (nn.LayerNorm, RMSNorm))

    def forward(self, hidden_states: Tensor, residual: Optional[Tensor] = None,
                inference_params=None, text_len=None, **mixer_kwargs):
        if not self.pre_norm:
            return self.post_norm_forward(hidden_states, residual, inference_params, **mixer_kwargs)
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            hidden_states, residual = layer_norm_fn(
                hidden_states, self.norm.weight, self.norm.bias,
                residual=residual, prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
                is_rms_norm=isinstance(self.norm, RMSNorm),
                text_len=text_len,
            )
        hidden_states = self.mixer(hidden_states, inference_params=inference_params,
                                   text_len=text_len, **mixer_kwargs)
        return hidden_states, residual

    def post_norm_forward(self, hidden_states, residual=None,
                          inference_params=None, **mixer_kwargs):
        new_hidden_states = self.mixer(hidden_states, inference_params=inference_params,
                                       **mixer_kwargs)
        if not self.fused_add_norm:
            new_hidden_states = self.norm(hidden_states + new_hidden_states)
        else:
            new_hidden_states = layer_norm_fn(
                new_hidden_states, self.norm.weight, self.norm.bias,
                residual=hidden_states, prenorm=False, residual_in_fp32=False,
                eps=self.norm.eps,
                is_rms_norm=isinstance(self.norm, RMSNorm),
            )
        return new_hidden_states, None


def create_mamba_block(d_model, ssm_cfg=None, norm_epsilon=1e-5, rms_norm=False,
                       residual_in_fp32=False, fused_add_norm=False,
                       layer_idx=None, device=None, dtype=None, pre_norm=True):
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    mixer_cls = partial(Mamba, layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm,
        eps=norm_epsilon, **factory_kwargs
    )
    block = BaseMambaBlock(
        d_model, mixer_cls, norm_cls=norm_cls,
        fused_add_norm=fused_add_norm, residual_in_fp32=residual_in_fp32,
        pre_norm=pre_norm,
    )
    block.layer_idx = layer_idx
    return block


# =============================================================================
# LocalModule (from Light-T2M, unchanged)
# =============================================================================

class LocalModule(nn.Module):
    """Local temporal refinement via depth-wise conv + GroupNorm."""
    def __init__(self, model_dim, num_groups=16, mask_padding=True):
        super().__init__()
        self.mask_padding = mask_padding
        self.conv = nn.Sequential(
            nn.Conv1d(model_dim, model_dim, 1, 1, 0),
            nn.Conv1d(model_dim, model_dim, 3, 1, 1, groups=model_dim),
            nn.GroupNorm(num_groups=num_groups, num_channels=model_dim),
            nn.ReLU(),
        )
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, x, x_mask, y, y_mask):
        if self.mask_padding:
            x = x * x_mask.unsqueeze(-1).float()
            y = y * y_mask.unsqueeze(-1).float()
        x = self.norm(x + self.conv(x.permute(0, 2, 1)).permute(0, 2, 1))
        return x, y


# =============================================================================
# MixedModule (from Light-T2M, unchanged except text_dim flexibility)
# =============================================================================

class MixedModule(nn.Module):
    """
    Local conv downsample → gated text injection → bidirectional Mamba → upsample + skip.

    Text injection: gated fusion y_hat = y * sigmoid(f([x, y])), then x_hat = fuse([x, y_hat])
    This works with a single text vector (B, D) broadcast across all positions.
    """
    def __init__(self, model_dim, build_mamba_block_fn, patch_size=4, mask_padding=True):
        super().__init__()
        self.patch_size = patch_size
        self.mask_padding = mask_padding

        # Local conv: downsample by patch_size
        self.local_conv = nn.Sequential(
            nn.Conv1d(model_dim, model_dim, 1, 1, 0),
            nn.ReLU(),
            nn.Conv1d(model_dim, model_dim, patch_size, patch_size, 0, groups=model_dim),
        )

        # Bidirectional Mamba (flip trick)
        self.global_mamba = build_mamba_block_fn(model_dim)

        # Skip connection fusion
        self.final_fc = nn.Linear(model_dim * 2, model_dim)
        self.norm = nn.LayerNorm(model_dim)

        # Gated text injection
        self.f_func = nn.Linear(model_dim * 2, model_dim)
        self.fuse_fn = nn.Linear(model_dim * 2, model_dim)

    def inject_text(self, x, y):
        """Gated text injection: x (B, L, D), y (B, 1, D) or (B, D)."""
        if y.dim() == 2:
            y = y.unsqueeze(1)
        y_repeat = y.expand(-1, x.shape[1], -1)
        y_hat = self.f_func(torch.cat([x, y_repeat], dim=-1))
        _y_hat = y_repeat * torch.sigmoid(y_hat)
        x_hat = self.fuse_fn(torch.cat([x, _y_hat], dim=-1))
        return x_hat

    def forward(self, x, x_mask, y, y_mask):
        if self.mask_padding:
            x = x * x_mask.unsqueeze(-1).float()
            y = y * y_mask.unsqueeze(-1).float()

        B, L, D = x.shape
        x1 = x[:, 1:]  # remove time_emb token

        # Pad to multiple of patch_size
        padding_size = x1.shape[1] % self.patch_size
        if padding_size != 0:
            x1 = torch.cat([x1, torch.zeros(B, self.patch_size - padding_size, D, device=x1.device)], dim=1)

        # Local conv downsample
        nx1 = self.local_conv(x1.permute(0, 2, 1)).permute(0, 2, 1)

        # Gated text injection
        x2 = self.inject_text(nx1, y)

        # Bidirectional Mamba: flip + concat for bidirectionality
        nx2, _ = self.global_mamba(torch.cat([x2.flip([1]), x2], dim=1))
        x2 = nx2[:, x2.shape[1]:]

        # Upsample back
        x2 = repeat(x2, "B L D -> B (L S) D", S=self.patch_size)

        # Skip connection
        nx = self.final_fc(torch.cat([x1, x2], dim=-1))

        # Remove padding
        if padding_size != 0:
            nx = nx[:, :-(self.patch_size - padding_size)]

        # Prepend time_emb token back
        out = torch.cat([x[:, :1], nx], dim=1)
        out = self.norm(out)
        return out, y


# =============================================================================
# StageBlock (from Light-T2M, unchanged)
# =============================================================================

class StageBlock(nn.Module):
    """One stage = LocalModule → MixedModule → LocalModule."""
    def __init__(self, in_dim, dim, build_mamba_block_fn, mask_padding,
                 num_groups=16, patch_size=4):
        super().__init__()
        self.local_module1 = LocalModule(model_dim=dim, num_groups=num_groups,
                                         mask_padding=mask_padding)
        self.mixed_module = MixedModule(model_dim=dim,
                                        build_mamba_block_fn=build_mamba_block_fn,
                                        patch_size=patch_size, mask_padding=mask_padding)
        self.local_module2 = LocalModule(model_dim=dim, num_groups=num_groups,
                                         mask_padding=mask_padding)
        self.input_proj = nn.Linear(in_dim, dim) if in_dim != dim else nn.Identity()
        self.y_proj = nn.Linear(in_dim, dim) if in_dim != dim else nn.Identity()

    def forward(self, x, x_mask, y, y_mask):
        x = self.input_proj(x)
        y_ = self.y_proj(y)
        x, _ = self.local_module1(x, x_mask, y_, y_mask)
        x, _ = self.mixed_module(x, x_mask, y_, y_mask)
        x, _ = self.local_module2(x, x_mask, y_, y_mask)
        return x, y


# =============================================================================
# Main Denoiser Network
# =============================================================================

class LightSignDenoiser(nn.Module):
    """
    Adapted LightT2M denoiser for sign language latent diffusion.

    Input:  noisy latent (B, 32, 256), text_emb (B, 1024), timestep (B,)
    Output: predicted clean latent (B, 32, 256)

    Architecture: [time_emb, latent] → pos_emb → StageBlock×N → output_proj
    Text conditioning via gated injection in each MixedModule.
    """
    def __init__(
        self,
        motion_dim=256,          # AE latent dimension D
        max_motion_len=32,       # Q-Former num_queries N (fixed)
        text_dim=1024,           # mBart encoder output dim
        pos_emb="cos",
        dropout=-1,
        # Stage config
        stage_dim="256*4",       # "256*4" = 4 stages of 256-dim each
        num_groups=16,
        patch_size=4,            # 4 for 32-len latent (8 tokens after downsample)
        # Mamba SSM config
        ssm_cfg=None,
        rms_norm=False,
        fused_add_norm=True,
    ):
        super().__init__()

        # Parse stage dimensions
        if "*" in str(stage_dim):
            base_dim = int(str(stage_dim).split("*")[0])
            stage_dims = [base_dim] * int(str(stage_dim).split("*")[1])
        else:
            stage_dims = [int(x) for x in str(stage_dim).split("-")]
            base_dim = stage_dims[0]

        # Positional embedding (+1 for time_emb token)
        if pos_emb == "cos":
            self.pos_emb = PositionEmbedding(max_motion_len, base_dim, dropout=0.1)
        elif pos_emb == "learn":
            self.pos_emb = PositionEmbedding(max_motion_len, base_dim, dropout=0.1, grad=True)
        else:
            raise ValueError(f"{pos_emb} not supported!")

        # Input projections
        self.m_input_proj = nn.Linear(motion_dim, base_dim)
        self.t_input_proj = nn.Linear(text_dim, base_dim)
        self.time_emb = nn.Linear(base_dim, base_dim)

        # Mamba block factory
        create_mamba_block_fn = partial(
            create_mamba_block,
            ssm_cfg=ssm_cfg or {"d_state": 16, "d_conv": 4, "expand": 2},
            norm_epsilon=1e-5,
            rms_norm=rms_norm,
            residual_in_fp32=False,
            fused_add_norm=fused_add_norm,
            pre_norm=False,
        )

        # Stage blocks
        modules = []
        cur_dim = base_dim
        for i, dim in enumerate(stage_dims):
            modules.append(StageBlock(
                cur_dim, dim, create_mamba_block_fn,
                mask_padding=True, num_groups=num_groups, patch_size=patch_size,
            ))
            cur_dim = dim
        self.layers = nn.ModuleList(modules)

        # Output projection
        if dropout > 0:
            self.m_output_proj = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(cur_dim, motion_dim)
            )
        else:
            self.m_output_proj = nn.Linear(cur_dim, motion_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize output projection to near-zero for stable diffusion start."""
        if isinstance(self.m_output_proj, nn.Sequential):
            nn.init.zeros_(self.m_output_proj[-1].weight)
            nn.init.zeros_(self.m_output_proj[-1].bias)
        else:
            nn.init.zeros_(self.m_output_proj.weight)
            nn.init.zeros_(self.m_output_proj.bias)

    def forward(self, motion, motion_mask, timestep, text):
        """
        Args:
            motion:      (B, N, motion_dim) noisy latent, N=32
            motion_mask: (B, N) bool mask (all True for fixed-length latent)
            timestep:    (B,) diffusion timestep
            text:        dict with "text_emb": (B, text_dim) pooled mBart embedding

        Returns:
            output: (B, N, motion_dim) predicted clean latent
        """
        # Project motion to base_dim
        motion = self.m_input_proj(motion)

        # Timestep embedding → (B, 1, base_dim)
        time_emb = self.time_emb(
            timestep_embedding(timestep, motion.shape[-1])
        ).unsqueeze(1)
        time_mask = torch.ones(time_emb.shape[0], 1, dtype=torch.bool, device=time_emb.device)

        # Text embedding → (B, 1, base_dim)
        text_feat = self.t_input_proj(text["text_emb"]).unsqueeze(1)
        text_mask = torch.ones(text_feat.shape[0], 1, dtype=torch.bool, device=text_feat.device)

        # Concat [time_emb, motion] and add positional embedding
        x = torch.cat([time_emb, motion], dim=1)          # (B, N+1, D)
        x_mask = torch.cat([time_mask, motion_mask], dim=1)  # (B, N+1)
        x = self.pos_emb(x)

        # Pass through stage blocks
        for layer in self.layers:
            x, text_feat = layer(x, x_mask, text_feat, text_mask)

        # Remove time_emb token, project back
        out = x[:, 1:]
        out = self.m_output_proj(out)
        return out


# =============================================================================
# Helper: lengths to mask
# =============================================================================

def lengths_to_mask(lengths, device):
    """Convert length tensor to boolean mask."""
    max_len = max(lengths)
    mask = torch.arange(max_len, device=device).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    return mask


# =============================================================================
# Quick test
# =============================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LightSignDenoiser(
        motion_dim=256, max_motion_len=32, text_dim=1024,
        stage_dim="256*4", patch_size=4,
        fused_add_norm=False, rms_norm=False,
    ).to(device)

    B, N, D = 4, 32, 256
    motion = torch.randn(B, N, D, device=device)
    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    timestep = torch.randint(0, 1000, (B,), device=device)
    text = {"text_emb": torch.randn(B, 1024, device=device)}

    out = model(motion, mask, timestep, text)
    print(f"Input:  {motion.shape}")
    print(f"Output: {out.shape}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,} ({n_params/1e6:.2f}M)")