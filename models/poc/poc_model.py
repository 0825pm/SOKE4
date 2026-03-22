"""
Text-to-Sign POC v2: mT5 Encoder-Decoder (LoRA) + Pose Head

Architecture:
    Text → mT5 Encoder (+LoRA) → encoder_hidden [B, N, 768]
                                       ↓ cross-attention (pretrained!)
    Learnable Frame Queries [1, T_max, 768] → mT5 Decoder (+LoRA)
                                       ↓ decoder_hidden [B, T_max, 768]
    Pose Head  → [B, T_max, pose_dim]
    Length Head → [B, 1]

Key advantage over v1:
    mT5 decoder's cross-attention is ALREADY pretrained to attend to
    encoder outputs. We just swap discrete token inputs for continuous
    frame queries via `inputs_embeds`, and project hidden states to poses.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MT5ForConditionalGeneration, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType


# ──────────────────────────────────────────────────────────
# Positional Encoding (for frame queries)
# ──────────────────────────────────────────────────────────
class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, D]

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ──────────────────────────────────────────────────────────
# Full Model: mT5 Encoder-Decoder + LoRA + Pose Heads
# ──────────────────────────────────────────────────────────
class Text2SignPOC(nn.Module):
    def __init__(
        self,
        mt5_name="google/mt5-base",
        t_max=400,
        pose_dim=133,
        dropout=0.1,
        # LoRA config
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_target_modules=None,
    ):
        super().__init__()
        self.t_max = t_max
        self.pose_dim = pose_dim

        # ──── Load full mT5 (encoder + decoder) ────
        self.mt5 = MT5ForConditionalGeneration.from_pretrained(mt5_name)
        self.d_model = self.mt5.config.d_model  # 768 for mt5-base

        # ──── Apply LoRA to BOTH encoder and decoder ────
        if lora_target_modules is None:
            # mT5 attention projection names
            lora_target_modules = ["q", "v", "k", "o"]

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM,
        )
        self.mt5 = get_peft_model(self.mt5, lora_config)
        self.mt5.print_trainable_parameters()

        # ──── Frame Queries (replaces token embeddings for decoder input) ────
        self.frame_queries = nn.Parameter(torch.randn(1, t_max, self.d_model) * 0.02)
        self.query_pe = SinusoidalPE(self.d_model, max_len=t_max, dropout=dropout)

        # ──── Pose Head: decoder hidden → pose coordinates ────
        self.pose_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, pose_dim),
        )

        # ──── Length Head: from encoder output ────
        self.length_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model // 2, 1),
        )

        # ──── Tokenizer ────
        self.tokenizer = AutoTokenizer.from_pretrained(mt5_name)

    def forward(self, input_ids, attention_mask):
        """
        input_ids:      [B, N]  (tokenized text)
        attention_mask:  [B, N]  (1=valid, 0=pad)

        Returns:
            pred_poses:  [B, T_max, pose_dim]
            pred_length: [B]
        """
        B = input_ids.size(0)

        # ──── Encoder ────
        encoder = self.mt5.get_encoder()
        encoder_outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        encoder_hidden = encoder_outputs.last_hidden_state  # [B, N, d_model]

        # ──── Decoder with continuous frame queries ────
        decoder_inputs = self.frame_queries.expand(B, -1, -1)  # [B, T_max, d_model]
        decoder_inputs = self.query_pe(decoder_inputs)

        decoder_attention_mask = torch.ones(B, self.t_max, dtype=torch.long, device=input_ids.device)

        decoder = self.mt5.get_decoder()
        decoder_outputs = decoder(
            inputs_embeds=decoder_inputs,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=attention_mask,
        )
        decoder_hidden = decoder_outputs.last_hidden_state  # [B, T_max, d_model]

        # ──── Pose prediction ────
        pred_poses = self.pose_head(decoder_hidden)  # [B, T_max, pose_dim]

        # ──── Length prediction (mean-pool encoder output) ────
        valid_mask = attention_mask.float()  # [B, N], 1=valid
        encoder_pooled = (encoder_hidden * valid_mask.unsqueeze(-1)).sum(1) / valid_mask.sum(1, keepdim=True).clamp(min=1)
        pred_length = self.length_head(encoder_pooled).squeeze(-1)  # [B]

        return pred_poses, pred_length

    @torch.no_grad()
    def generate(self, texts, device="cuda"):
        """
        Inference: list of strings → list of np.ndarray [T_i, pose_dim]
        """
        self.eval()
        encoding = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        input_ids = encoding.input_ids.to(device)
        attention_mask = encoding.attention_mask.to(device)

        pred_poses, pred_lengths = self.forward(input_ids, attention_mask)

        results = []
        for i in range(len(texts)):
            length = int(pred_lengths[i].clamp(min=4, max=self.t_max).round().item())
            length = (length // 4) * 4
            length = max(length, 4)
            results.append(pred_poses[i, :length].cpu().numpy())

        return results

    def get_trainable_params_info(self):
        """Print parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        print(f"Total params:     {total:>12,}")
        print(f"Trainable params: {trainable:>12,}  ({100*trainable/total:.1f}%)")
        print(f"Frozen params:    {frozen:>12,}  ({100*frozen/total:.1f}%)")
        print()

        modules = {
            "mT5 (enc+dec)": self.mt5,
            "frame_queries": self.frame_queries,
            "pose_head": self.pose_head,
            "length_head": self.length_head,
        }
        for name, mod in modules.items():
            if isinstance(mod, nn.Parameter):
                t = mod.numel()
                tr = t if mod.requires_grad else 0
            else:
                t = sum(p.numel() for p in mod.parameters())
                tr = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            print(f"  {name:20s}: total={t:>12,}  trainable={tr:>12,}")


# ──────────────────────────────────────────────────────────
# Loss Functions
# ──────────────────────────────────────────────────────────
class Text2SignLoss(nn.Module):
    """
    Combined loss:
      1. Pose reconstruction (smooth L1, part-weighted, masked)
      2. Velocity loss (temporal derivative matching)
      3. Length prediction loss (L1)
    """
    def __init__(
        self,
        pose_dim=133,
        lambda_vel=0.5,
        lambda_len=0.1,
        part_weights=None,
    ):
        super().__init__()
        self.lambda_vel = lambda_vel
        self.lambda_len = lambda_len

        if part_weights is None:
            w = torch.ones(pose_dim)
            if pose_dim == 133:
                w[0:3] = 0.3      # neck
                w[3:30] = 0.5     # upper body
                w[30:75] = 1.0    # left hand
                w[75:120] = 1.0   # right hand
                w[120:123] = 0.5  # jaw
                w[123:133] = 0.3  # expression
            elif pose_dim == 120:
                w[0:3] = 0.3
                w[3:30] = 0.5
                w[30:75] = 1.0
                w[75:120] = 1.0
        else:
            w = part_weights

        self.register_buffer("part_w", w)

    def forward(self, pred_poses, gt_poses, pred_len, gt_len, gt_mask):
        """
        pred_poses: [B, T_max, D]
        gt_poses:   [B, T_max, D]  (zero-padded)
        pred_len:   [B]
        gt_len:     [B]
        gt_mask:    [B, T_max]  (True = valid frame)
        """
        # 1. Pose Reconstruction
        diff = F.smooth_l1_loss(pred_poses, gt_poses, reduction='none')
        diff = diff * self.part_w[None, None, :]
        diff = diff * gt_mask.unsqueeze(-1).float()
        n_valid = gt_mask.sum().clamp(min=1)
        loss_recon = diff.sum() / (n_valid * pred_poses.size(-1))

        # 2. Velocity Loss
        if self.lambda_vel > 0:
            vel_pred = pred_poses[:, 1:] - pred_poses[:, :-1]
            vel_gt = gt_poses[:, 1:] - gt_poses[:, :-1]
            vel_mask = gt_mask[:, 1:] & gt_mask[:, :-1]
            vel_diff = F.smooth_l1_loss(vel_pred, vel_gt, reduction='none')
            vel_diff = vel_diff * self.part_w[None, None, :]
            vel_diff = vel_diff * vel_mask.unsqueeze(-1).float()
            n_vel = vel_mask.sum().clamp(min=1)
            loss_vel = vel_diff.sum() / (n_vel * pred_poses.size(-1))
        else:
            loss_vel = torch.tensor(0.0, device=pred_poses.device)

        # 3. Length Loss
        loss_len = F.l1_loss(pred_len, gt_len.float())

        loss = loss_recon + self.lambda_vel * loss_vel + self.lambda_len * loss_len

        return {
            "loss": loss,
            "loss_recon": loss_recon.detach(),
            "loss_vel": loss_vel.detach(),
            "loss_len": loss_len.detach(),
        }


# ──────────────────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Text2Sign POC v2 — mT5 Encoder-Decoder + LoRA")
    print("=" * 60)

    model = Text2SignPOC(
        mt5_name="google/mt5-base",
        t_max=400,
        pose_dim=133,
        lora_r=16,
        lora_alpha=32,
    )
    model.get_trainable_params_info()

    # Dummy forward
    tokenizer = model.tokenizer
    texts = ["a person signs hello", "一个人在打手语"]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")

    pred_poses, pred_len = model(enc.input_ids, enc.attention_mask)
    print(f"\nInput:  input_ids={enc.input_ids.shape}")
    print(f"Output: pred_poses={pred_poses.shape}, pred_len={pred_len.shape}")

    # Loss test
    criterion = Text2SignLoss(pose_dim=133)
    gt_poses = torch.randn(2, 400, 133)
    gt_len = torch.tensor([200, 150])
    gt_mask = torch.arange(400).unsqueeze(0).expand(2, -1) < gt_len.unsqueeze(1)

    losses = criterion(pred_poses, gt_poses, pred_len, gt_len, gt_mask)
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")

    print("\n✅ v2 architecture verification passed!")