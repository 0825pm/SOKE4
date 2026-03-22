"""
MaskGIT LM — Drop-in replacement for SOKE's Mbart_Based_MLM.

Matches the exact interface that MotionGPT.train_lm_forward() and
MotionGPT.val_t2m_forward() expect:

    Training:
        outputs = self.lm(texts, tokens_ref, lengths, tasks, src=src, name=name)
        → {'loss': tensor, 'loss_hand': tensor, 'loss_rhand': tensor}

    Inference:
        results = self.lm.generate_conditional(texts, lengths, stage, tasks, src, name)
        → {'outputs_tokens': [list], 'outputs_tokens_hand': [list], 'outputs_tokens_rhand': [list]}

Uses mBart encoder (frozen) for text conditioning + MaskGIT for token prediction.
"""

import os
import torch
import torch.nn as nn
from typing import List, Optional
from transformers import MBartForConditionalGeneration, MBartTokenizer

from mGPT.archs.maskgit_sign import MaskGITSign


class MaskGIT_LM(nn.Module):

    def __init__(
        self,
        model_path: str,
        model_type: str = "maskgit",
        stage: str = "lm_pretrain",
        motion_codebook_size: int = 96,
        hand_codebook_size: int = 192,
        rhand_codebook_size: int = 192,
        framerate: float = 20.0,
        down_t: int = 4,
        max_length: int = 256,
        num_heads: int = 3,
        # MaskGIT-specific
        maskgit_d_model: int = 512,
        maskgit_n_heads: int = 8,
        maskgit_n_layers: int = 8,
        maskgit_ff_dim: int = 2048,
        maskgit_dropout: float = 0.1,
        maskgit_max_seq_len: int = 100,
        # Inference
        maskgit_num_steps: int = 10,
        maskgit_temperature: float = 1.0,
        maskgit_cfg_scale: float = 0.0,
        # Unused (kept for config compatibility with mBart)
        new_token_type: str = "insert",
        predict_ratio: float = 0.2,
        inbetween_ratio: float = 0.25,
        lora: bool = False,
        quota_ratio: float = 0.5,
        noise_density: float = 0.15,
        mean_noise_span_length: int = 3,
        **kwargs,
    ):
        super().__init__()

        self.model_type = model_type
        self.max_length = max_length
        self.framerate = framerate
        self.down_t = down_t
        self.num_heads = num_heads
        self.m_codebook_size = motion_codebook_size
        self.hand_codebook_size = hand_codebook_size
        self.rhand_codebook_size = rhand_codebook_size

        # Inference params
        self.num_steps = maskgit_num_steps
        self.temperature = maskgit_temperature
        self.cfg_scale = maskgit_cfg_scale

        # ──── mBart Encoder (frozen, for text conditioning) ────
        self.tokenizer = MBartTokenizer.from_pretrained(model_path, legacy=True)
        mbart = MBartForConditionalGeneration.from_pretrained(model_path)
        self.text_encoder = mbart.get_encoder()
        self.d_text = mbart.config.d_model  # 1024

        # Add language tokens (same as SOKE)
        new_lang_tokens = ['en_ASL', 'zh_CSL', 'de_DGS']
        self.tokenizer.add_tokens(new_lang_tokens, special_tokens=True)
        self.text_encoder.resize_token_embeddings(len(self.tokenizer))

        # Freeze text encoder
        self.text_encoder.eval()
        for p in self.text_encoder.parameters():
            p.requires_grad_(False)

        # Language token mapping
        self.src2lang = {'how2sign': 'en_XX', 'csl': 'zh_CN', 'phoenix': 'de_DE'}

        # ──── MaskGIT model ────
        self.maskgit = MaskGITSign(
            d_model=maskgit_d_model,
            n_heads=maskgit_n_heads,
            n_layers=maskgit_n_layers,
            ff_dim=maskgit_ff_dim,
            dropout=maskgit_dropout,
            max_seq_len=maskgit_max_seq_len,
            d_text=self.d_text,
        )

        total, trainable = self.maskgit.get_param_count()
        print(f"[MaskGIT_LM] MaskGIT params: {total/1e6:.2f}M (trainable: {trainable/1e6:.2f}M)")
        print(f"[MaskGIT_LM] Text encoder: {self.d_text}D (frozen)")

    # ──────────────────────────────────────────────────────
    # Text Encoding (frozen mBart encoder)
    # ──────────────────────────────────────────────────────
    @torch.no_grad()
    def encode_text(self, texts: List[str], src: List[str] = None):
        """Encode text using frozen mBart encoder."""
        device = next(self.maskgit.parameters()).device

        encoding = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        input_ids = encoding.input_ids.to(device)
        attention_mask = encoding.attention_mask.to(device)

        # Correct language tokens (same as SOKE)
        if src is not None:
            token_lengths = attention_mask.sum(dim=1)
            for i, s in enumerate(src):
                lang = self.src2lang.get(s, 'en_XX')
                lang_id = self.tokenizer.convert_tokens_to_ids(lang)
                input_ids[i, token_lengths[i] - 1] = lang_id

        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_emb = outputs.last_hidden_state   # [B, N, 1024]
        text_mask = (attention_mask == 0)       # True = PAD

        return text_emb, text_mask

    # ──────────────────────────────────────────────────────
    # Training forward (called by MotionGPT.train_lm_forward)
    # ──────────────────────────────────────────────────────
    def forward(self, texts, tokens_ref, lengths, tasks=None,
                src=None, name=None, **kwargs):
        """
        texts:      list of strings [B]
        tokens_ref: [B, T, 3] int64 — GT tokens (body, lhand, rhand)
        lengths:    list of int [B] — valid token lengths
        src:        list of str [B] — dataset source
        tasks:      ignored (for compatibility)

        Returns: {'loss': tensor, 'loss_hand': tensor, 'loss_rhand': tensor}
        """
        # Encode text
        text_emb, text_mask = self.encode_text(texts, src)

        # Convert lengths to tensor
        if not isinstance(lengths, torch.Tensor):
            lengths_t = torch.tensor(lengths, dtype=torch.long, device=text_emb.device)
        else:
            lengths_t = lengths.to(text_emb.device)

        # MaskGIT loss
        loss_dict = self.maskgit.compute_loss(
            tokens_ref.to(text_emb.device).long(),
            text_emb, text_mask,
            lengths_t,
        )

        # Map to SOKE's expected output format
        # GPTLosses sums: gpt_loss + gpthand_loss + gptrhand_loss
        # So we split: body+len | lhand | rhand (each counted once)
        loss_body_with_len = loss_dict['loss_body'] + 0.1 * loss_dict['loss_len']
        return {
            'loss': loss_body_with_len,             # body CE + length loss (has grad)
            'loss_hand': loss_dict['loss_lhand'],   # lhand CE (has grad)
            'loss_rhand': loss_dict['loss_rhand'],  # rhand CE (has grad)
            'acc_body': loss_dict['acc_body'],
            'acc_lhand': loss_dict['acc_lhand'],
            'acc_rhand': loss_dict['acc_rhand'],
        }

    # ──────────────────────────────────────────────────────
    # Generation (called by MotionGPT.val_t2m_forward)
    # ──────────────────────────────────────────────────────
    @torch.no_grad()
    def generate_conditional(self, texts=None, lengths=None,
                             stage='test', tasks=None,
                             src=None, name=None, **kwargs):
        """
        Generate motion tokens from text.

        Returns: {
            'outputs_tokens':      list of [T_i] body token tensors,
            'outputs_tokens_hand': list of [T_i] lhand token tensors,
            'outputs_tokens_rhand': list of [T_i] rhand token tensors,
        }
        """
        # Encode text
        text_emb, text_mask = self.encode_text(texts, src)

        # Determine generation length per sample
        if lengths is not None:
            if isinstance(lengths, torch.Tensor):
                gen_lengths = lengths.tolist()
            else:
                gen_lengths = list(lengths)
        else:
            gen_lengths = [self.maskgit.max_seq_len] * len(texts)

        # Token lengths = frame lengths // 4
        # (SOKE convention: lengths in dataset are already in token space for CB dataset)
        # But val_t2m_forward passes frame-space lengths from the eval dataset
        # We need to handle both cases

        outputs_body = []
        outputs_lhand = []
        outputs_rhand = []

        for i in range(len(texts)):
            T = gen_lengths[i]
            # If T > max_seq_len, it's frame-space → convert to token-space
            if T > self.maskgit.max_seq_len:
                T = T // self.down_t
            T = min(T, self.maskgit.max_seq_len)
            T = max(T, 1)

            # Generate for single sample
            gen_tokens = self.maskgit.generate(
                text_emb[i:i+1], text_mask[i:i+1],
                T=T,
                num_steps=self.num_steps,
                temperature=self.temperature,
            )
            # gen_tokens: [1, T, 3]

            outputs_body.append(gen_tokens[0, :, 0])    # [T]
            outputs_lhand.append(gen_tokens[0, :, 1])   # [T]
            outputs_rhand.append(gen_tokens[0, :, 2])    # [T]

        return {
            'outputs_tokens': outputs_body,
            'outputs_tokens_hand': outputs_lhand,
            'outputs_tokens_rhand': outputs_rhand,
        }

    # ──────────────────────────────────────────────────────
    # Compatibility stubs
    # ──────────────────────────────────────────────────────
    def generate_direct(self, texts, do_sample=True, **kwargs):
        """Stub for compatibility."""
        raise NotImplementedError("MaskGIT uses generate_conditional")