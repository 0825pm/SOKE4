"""
MaskSign LM: MoMask Architecture for 3-Codebook Sign Language
===============================================================
Pipeline:
  1. mBART+LoRA → cond_vector (B, 1024)
  2. BodyMaskTransformer: text → body codes (masked iterative, MoMask 원본)
  3. PartResidualTransformer: text + body_embed → lhand codes (1-shot)
  4. PartResidualTransformer: text + body_embed + lhand_embed → rhand codes (1-shot)

MoMask ResidualTransformer 핵심 재현:
  - body codes → body_emb lookup → history_sum
  - history_sum을 lhand transformer에 입력
  - lhand codes → lhand_emb lookup → history_sum += lhand_emb
  - history_sum을 rhand transformer에 입력
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict
from transformers import MBartTokenizer, MBartModel

from .masked_transformer import BodyMaskTransformer, PartResidualTransformer

SRC_TO_LANG = {'how2sign': 'en_XX', 'csl': 'zh_CN', 'phoenix': 'de_DE'}
SRC_TO_IDX = {'how2sign': 0, 'csl': 1, 'phoenix': 2}


class MaskSignLM(nn.Module):

    def __init__(
        self,
        model_path='deps/mbart-h2s-csl-phoenix',
        model_type='mbart_masksign', stage='lm_pretrain',
        motion_codebook_size=96, hand_codebook_size=192, rhand_codebook_size=192,
        framerate=20.0, down_t=4, max_length=200, num_heads=3,
        # Transformer params (MoMask defaults)
        latent_dim=384, ff_size=1024, num_layers=8, num_attn_heads=6,
        dropout=0.1, cond_drop_prob=0.1, code_dim=512,
        # ResidualTransformer (lighter)
        res_num_layers=4,
        # Inference
        num_infer_steps=10, cfg_scale=4, temperature=1.0,
        # LoRA
        lora_r=16, lora_alpha=32, lora_dropout=0.1, lora_target_modules=None,
        **kwargs,
    ):
        super().__init__()
        self.m_codebook_size = motion_codebook_size
        self.hand_codebook_size = hand_codebook_size
        self.rhand_codebook_size = rhand_codebook_size
        self.num_infer_steps = num_infer_steps
        self.cfg_scale = cfg_scale
        self.temperature = temperature
        self.max_length = max_length
        self.framerate = framerate
        self.down_t = down_t
        self.code_dim = code_dim
        self.model_type = model_type
        self.stage = stage

        # ---- mBART Encoder + LoRA ----
        self.tokenizer = MBartTokenizer.from_pretrained(model_path, legacy=True)
        self.tokenizer.add_tokens(['en_ASL', 'zh_CSL', 'de_DGS'], special_tokens=True)
        mbart = MBartModel.from_pretrained(model_path)
        mbart.resize_token_embeddings(len(self.tokenizer))
        self.text_encoder = mbart.encoder
        del mbart

        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "v_proj"]
        self._apply_lora(lora_r, lora_alpha, lora_dropout, lora_target_modules)

        # ---- src embedding (added to cond_vector) ----
        self.src_proj = nn.Linear(3, 1024)

        # ---- Body: MaskTransformer (MoMask 원본) ----
        self.body_transformer = BodyMaskTransformer(
            code_dim=code_dim, latent_dim=latent_dim, ff_size=ff_size,
            num_layers=num_layers, num_heads=num_attn_heads,
            dropout=dropout, cond_dim=1024, cond_drop_prob=cond_drop_prob,
            num_tokens=motion_codebook_size,
        )

        # ---- Lhand: ResidualTransformer (body_embed → lhand) ----
        self.lhand_transformer = PartResidualTransformer(
            code_dim=code_dim, latent_dim=latent_dim, ff_size=ff_size,
            num_layers=res_num_layers, num_heads=num_attn_heads,
            dropout=dropout, cond_dim=1024, cond_drop_prob=cond_drop_prob,
            num_tokens=hand_codebook_size,
        )

        # ---- Rhand: ResidualTransformer (body+lhand embed → rhand) ----
        self.rhand_transformer = PartResidualTransformer(
            code_dim=code_dim, latent_dim=latent_dim, ff_size=ff_size,
            num_layers=res_num_layers, num_heads=num_attn_heads,
            dropout=dropout, cond_dim=1024, cond_drop_prob=cond_drop_prob,
            num_tokens=rhand_codebook_size,
        )

        # ---- Embeddings for history_sum (MoMask 방식) ----
        # body codes → embedding → lhand/rhand transformer의 입력
        self.body_code_emb = nn.Embedding(motion_codebook_size + 1, code_dim)  # +1 pad
        self.lhand_code_emb = nn.Embedding(hand_codebook_size + 1, code_dim)   # +1 pad

    def _apply_lora(self, r, alpha, dropout, target_modules):
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        try:
            from peft import LoraConfig, get_peft_model
            config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                target_modules=target_modules, bias="none")
            self.text_encoder = get_peft_model(self.text_encoder, config)
            self._lora_method = 'peft'
            total = sum(p.numel() for p in self.text_encoder.parameters())
            trainable = sum(p.numel() for p in self.text_encoder.parameters() if p.requires_grad)
            print(f"[LoRA] {total/1e6:.1f}M total, {trainable/1e6:.2f}M trainable")
        except ImportError:
            print("[LoRA] peft not found")
            self._lora_method = 'none'

    @property
    def _device(self):
        return next(self.body_transformer.parameters()).device

    def get_encoder_trainable_params(self):
        return [p for p in self.text_encoder.parameters() if p.requires_grad]

    def encode_text(self, texts, src):
        device = self._device
        if src is not None:
            self.tokenizer.src_lang = SRC_TO_LANG.get(src[0], 'en_XX')
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=128, return_tensors='pt').to(device)
        out = self.text_encoder(input_ids=enc['input_ids'],
                                attention_mask=enc['attention_mask'])
        hidden = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
        attn_mask = enc['attention_mask'].unsqueeze(-1).float()
        cond = (hidden * attn_mask).sum(dim=1) / attn_mask.sum(dim=1).clamp(min=1)

        # Add src info
        src_ids = torch.tensor([SRC_TO_IDX.get(s, 0) for s in src], dtype=torch.long, device=device)
        src_onehot = F.one_hot(src_ids, 3).float()
        cond = cond + self.src_proj(src_onehot)

        return cond  # (B, 1024)

    # =========================================================================
    # Training
    # =========================================================================

    def forward(self, texts, motion_tokens, lengths,
                tasks=None, src=None, name=None):
        device = self._device

        gt_body = motion_tokens[..., 0].long().to(device)
        gt_lhand = motion_tokens[..., 1].long().to(device)
        gt_rhand = motion_tokens[..., 2].long().to(device)
        m_lens = torch.tensor(lengths, device=device).long()

        cond_vector = self.encode_text(texts, src)

        # ---- Stage 1: Body (MaskTransformer, BERT masking) ----
        loss_body, _, acc_body = self.body_transformer(gt_body, cond_vector, m_lens)

        # ---- Stage 2: Lhand (ResidualTransformer, body_embed as input) ----
        body_embed = self.body_code_emb(gt_body.clamp(max=self.m_codebook_size))
        if self.training:
            # Fix 1: Embedding noise (teacher forcing 완화)
            body_embed = body_embed + torch.randn_like(body_embed) * 0.1
            # Fix 2: Token dropout — 10% 위치의 embedding을 0으로 (부분 정보 손실 시뮬레이션)
            drop_mask = (torch.rand(body_embed.shape[:2], device=device) < 0.1).unsqueeze(-1)
            body_embed = body_embed.masked_fill(drop_mask, 0.0)
        loss_lhand, _, acc_lhand = self.lhand_transformer(body_embed, gt_lhand, cond_vector, m_lens)

        # ---- Stage 3: Rhand (ResidualTransformer, body+lhand embed) ----
        lhand_embed = self.lhand_code_emb(gt_lhand.clamp(max=self.hand_codebook_size))
        history_sum = body_embed + lhand_embed
        if self.training:
            history_sum = history_sum + torch.randn_like(history_sum) * 0.1
            drop_mask = (torch.rand(history_sum.shape[:2], device=device) < 0.1).unsqueeze(-1)
            history_sum = history_sum.masked_fill(drop_mask, 0.0)
        loss_rhand, _, acc_rhand = self.rhand_transformer(history_sum, gt_rhand, cond_vector, m_lens)

        total_loss = loss_body + loss_lhand + loss_rhand

        return {
            'loss': total_loss,
            'loss_body': loss_body.detach(), 'loss_lhand': loss_lhand.detach(),
            'loss_rhand': loss_rhand.detach(),
            'acc_body': acc_body, 'acc_lhand': acc_lhand, 'acc_rhand': acc_rhand,
        }

    # =========================================================================
    # Inference: body(iterative) → lhand(1-shot) → rhand(1-shot)
    # =========================================================================

    @torch.no_grad()
    def generate_conditional(self, texts=None, motion_tokens=None,
                             hand_tokens=None, lengths=None, task="t2m",
                             with_len=False, stage='train', tasks=None,
                             src=None, name=None):
        device = self._device
        B = len(texts)
        cond_vector = self.encode_text(texts, src)
        m_lens = torch.tensor(lengths, device=device).long() if lengths else torch.full((B,), 30, device=device).long()

        # Phase 1: Body (MaskGIT iterative, 10 steps)
        body_ids = self.body_transformer.generate(
            cond_vector, m_lens, timesteps=self.num_infer_steps,
            cond_scale=self.cfg_scale, temperature=self.temperature)

        # Phase 2: Lhand (1-shot, body visible)
        body_ids_safe = body_ids.clamp(min=0, max=self.m_codebook_size)
        body_embed = self.body_code_emb(body_ids_safe)
        lhand_ids = self.lhand_transformer.generate(
            body_embed, cond_vector, m_lens,
            cond_scale=self.cfg_scale, temperature=self.temperature)

        # Phase 3: Rhand (1-shot, body+lhand visible)
        lhand_ids_safe = lhand_ids.clamp(min=0, max=self.hand_codebook_size)
        lhand_embed = self.lhand_code_emb(lhand_ids_safe)
        history_sum = body_embed + lhand_embed
        rhand_ids = self.rhand_transformer.generate(
            history_sum, cond_vector, m_lens,
            cond_scale=self.cfg_scale, temperature=self.temperature)

        # Pack results
        out_body, out_lhand, out_rhand = [], [], []
        for i in range(B):
            L = lengths[i] if lengths else 30
            out_body.append(body_ids[i, :L].clamp(min=0))
            out_lhand.append(lhand_ids[i, :L].clamp(min=0))
            out_rhand.append(rhand_ids[i, :L].clamp(min=0))

        return {
            'outputs_tokens': out_body,
            'outputs_tokens_hand': out_lhand,
            'outputs_tokens_rhand': out_rhand,
            'cleaned_text': None, 'cleaned_text_hand': None,
            'cleaned_text_rhand': None,
        }