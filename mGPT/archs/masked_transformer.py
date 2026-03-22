"""
MoMask Direct Port: MaskTransformer + ResidualTransformer
==========================================================
MoMask (CVPR 2024) 구조를 그대로 적용:

  MaskTransformer:     text → body codes     (BERT masking, iterative decode)
  ResidualTransformer: text + body_emb → lhand codes    (1-shot)
  ResidualTransformer: text + body_emb + lhand_emb → rhand codes (1-shot)

MoMask ResidualTransformer 핵심:
  - 입력: 이전 layer embedding의 누적합 (연속 벡터!)
  - 출력: 현재 layer token ID (CE classification)
  - token ID가 아니라 embedding을 입력으로 받음
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from einops import rearrange, repeat
from functools import partial
from torch.distributions.categorical import Categorical


# =============================================================================
# MoMask tools — 원본 그대로
# =============================================================================

def lengths_to_mask(lengths, max_len):
    return torch.arange(max_len, device=lengths.device).expand(
        len(lengths), max_len) < lengths.unsqueeze(1)

def uniform(shape, device=None):
    return torch.zeros(shape, device=device).float().uniform_(0, 1)

def cosine_schedule(t):
    return torch.cos(t * math.pi * 0.5)

def get_mask_subset_prob(mask, prob):
    return torch.bernoulli(mask.float(), p=prob).bool() & mask

def top_k(logits, thres=0.9, dim=1):
    k = math.ceil((1 - thres) * logits.shape[dim])
    val, ind = logits.topk(k, dim=dim)
    probs = torch.full_like(logits, float('-inf'))
    probs.scatter_(dim, ind, val)
    return probs

def gumbel_noise(t):
    noise = torch.zeros_like(t).uniform_(0, 1)
    return -torch.log(-torch.log(noise.clamp(min=1e-20)).clamp(min=1e-20))

def gumbel_sample(t, temperature=1., dim=1):
    return ((t / max(temperature, 1e-10)) + gumbel_noise(t)).argmax(dim=dim)

def cal_performance(pred, labels, ignore_index=None, smoothing=0.):
    loss = cal_loss(pred, labels, ignore_index, smoothing=smoothing)
    pred_id = torch.argmax(pred, dim=1)
    mask = labels.ne(ignore_index)
    n_correct = pred_id.eq(labels).masked_select(mask)
    acc = torch.mean(n_correct.float()).item() if n_correct.numel() > 0 else 0.0
    return loss, pred_id, acc

def cal_loss(pred, labels, ignore_index=None, smoothing=0.):
    if smoothing:
        space = 2
        n_class = pred.size(1)
        mask = labels.ne(ignore_index)
        one_hot = rearrange(F.one_hot(labels.clamp(min=0), n_class + space),
                            'a ... b -> a b ...')[:, :n_class]
        sm_one_hot = one_hot * (1 - smoothing) + (1 - one_hot) * smoothing / (n_class - 1)
        neg_log_prb = -F.log_softmax(pred, dim=1)
        loss = (sm_one_hot * neg_log_prb).sum(dim=1)
        loss = torch.mean(loss.masked_select(mask))
    else:
        loss = F.cross_entropy(pred, labels, ignore_index=ignore_index)
    return loss


# =============================================================================
# MoMask Modules — 원본 그대로
# =============================================================================

class InputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()
        self.poseEmbedding = nn.Linear(input_feats, latent_dim)

    def forward(self, x):
        x = x.permute(1, 0, 2)  # (B, T, D) → (T, B, D)
        return self.poseEmbedding(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


class OutputProcess_Bert(nn.Module):
    def __init__(self, out_feats, latent_dim):
        super().__init__()
        self.dense = nn.Linear(latent_dim, latent_dim)
        self.transform_act_fn = F.gelu
        self.LayerNorm = nn.LayerNorm(latent_dim, eps=1e-12)
        self.poseFinal = nn.Linear(latent_dim, out_feats)

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        output = self.poseFinal(hidden_states)  # (T, B, out_feats)
        return output.permute(1, 2, 0)  # (B, out_feats, T)


class OutputProcess(nn.Module):
    """ResidualTransformer용: code_dim 출력 (projection 전)."""
    def __init__(self, out_feats, latent_dim):
        super().__init__()
        self.dense = nn.Linear(latent_dim, latent_dim)
        self.transform_act_fn = F.gelu
        self.LayerNorm = nn.LayerNorm(latent_dim, eps=1e-12)
        self.poseFinal = nn.Linear(latent_dim, out_feats)

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        output = self.poseFinal(hidden_states)  # (T, B, out_feats)
        return output.permute(1, 2, 0)  # (B, out_feats, T)


# =============================================================================
# MaskTransformer: text → body codes (MoMask 원본)
# =============================================================================

class BodyMaskTransformer(nn.Module):
    """MoMask MaskTransformer 원본. body codebook 1개만 예측."""

    def __init__(self, code_dim=512, latent_dim=384, ff_size=1024,
                 num_layers=8, num_heads=6, dropout=0.1,
                 cond_dim=1024, cond_drop_prob=0.1,
                 num_tokens=96, **kwargs):
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_drop_prob = cond_drop_prob
        self.num_tokens = num_tokens

        _num_tokens = num_tokens + 2  # +mask, +pad
        self.mask_id = num_tokens
        self.pad_id = num_tokens + 1

        self.token_emb = nn.Embedding(_num_tokens, code_dim)
        self.input_process = InputProcess(code_dim, latent_dim)
        self.position_enc = PositionalEncoding(latent_dim, dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=num_heads,
            dim_feedforward=ff_size, dropout=dropout,
            activation='gelu', batch_first=False)
        self.seqTransEncoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        self.cond_emb = nn.Linear(cond_dim, latent_dim)
        self.output_process = OutputProcess_Bert(num_tokens, latent_dim)
        self.noise_schedule = cosine_schedule

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def mask_cond(self, cond, force_mask=False):
        bs, d = cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_drop_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_drop_prob).view(bs, 1)
            return cond * (1. - mask)
        return cond

    def trans_forward(self, motion_ids, cond, padding_mask, force_mask=False):
        """MoMask trans_forward 원본."""
        cond = self.mask_cond(cond, force_mask=force_mask)
        x = self.token_emb(motion_ids)
        x = self.input_process(x)
        cond = self.cond_emb(cond).unsqueeze(0)
        x = self.position_enc(x)
        xseq = torch.cat([cond, x], dim=0)
        padding_mask = torch.cat([torch.zeros_like(padding_mask[:, 0:1]), padding_mask], dim=1)
        output = self.seqTransEncoder(xseq, src_key_padding_mask=padding_mask)[1:]
        return self.output_process(output)

    def forward(self, ids, cond_vector, m_lens):
        """MoMask forward 원본: BERT masking + CE loss."""
        bs, ntokens = ids.shape
        device = ids.device

        non_pad_mask = lengths_to_mask(m_lens, ntokens)
        ids = torch.where(non_pad_mask, ids, self.pad_id)

        # Cosine schedule mask
        rand_time = uniform((bs,), device=device)
        rand_mask_probs = self.noise_schedule(rand_time)
        num_token_masked = (ntokens * rand_mask_probs).round().clamp(min=1)
        batch_randperm = torch.rand((bs, ntokens), device=device).argsort(dim=-1)
        mask = batch_randperm < num_token_masked.unsqueeze(-1)
        mask &= non_pad_mask

        labels = torch.where(mask, ids, self.mask_id)
        x_ids = ids.clone()

        # BERT masking
        mask_rid = get_mask_subset_prob(mask, 0.1)
        x_ids = torch.where(mask_rid, torch.randint_like(x_ids, high=self.num_tokens), x_ids)
        mask_mid = get_mask_subset_prob(mask & ~mask_rid, 0.88)
        x_ids = torch.where(mask_mid, self.mask_id, x_ids)

        logits = self.trans_forward(x_ids, cond_vector, ~non_pad_mask)
        ce_loss, pred_id, acc = cal_performance(logits, labels, ignore_index=self.mask_id, smoothing=0.1)
        return ce_loss, pred_id, acc

    def forward_with_cond_scale(self, motion_ids, cond_vector, padding_mask, cond_scale=3):
        logits = self.trans_forward(motion_ids, cond_vector, padding_mask)
        if cond_scale == 1:
            return logits
        aux_logits = self.trans_forward(motion_ids, cond_vector, padding_mask, force_mask=True)
        return aux_logits + (logits - aux_logits) * cond_scale

    @torch.no_grad()
    def generate(self, cond_vector, m_lens, timesteps=10, cond_scale=4,
                 temperature=1, topk_filter_thres=0.9):
        """MoMask generate 원본."""
        device = cond_vector.device
        seq_len = m_lens.max().item()
        batch_size = cond_vector.shape[0]

        padding_mask = ~lengths_to_mask(m_lens, seq_len)
        ids = torch.where(padding_mask, self.pad_id, self.mask_id)
        scores = torch.where(padding_mask, 1e5, 0.)

        for timestep, steps_until_x0 in zip(
                torch.linspace(0, 1, timesteps, device=device),
                reversed(range(timesteps))):
            rand_mask_prob = self.noise_schedule(timestep)
            num_token_masked = torch.round(rand_mask_prob * m_lens.float()).clamp(min=1)

            sorted_indices = scores.argsort(dim=1)
            ranks = sorted_indices.argsort(dim=1)
            is_mask = ranks < num_token_masked.unsqueeze(-1)
            ids = torch.where(is_mask, self.mask_id, ids)

            logits = self.forward_with_cond_scale(ids, cond_vector, padding_mask, cond_scale=cond_scale)
            logits = logits.permute(0, 2, 1)
            filtered_logits = top_k(logits, topk_filter_thres, dim=-1)

            probs = F.softmax(filtered_logits / temperature, dim=-1)
            pred_ids = Categorical(probs).sample()
            ids = torch.where(is_mask, pred_ids, ids)

            probs_without_temperature = logits.softmax(dim=-1)
            scores = probs_without_temperature.gather(2, pred_ids.unsqueeze(-1)).squeeze(-1)
            scores = scores.masked_fill(~is_mask, 1e5)

        ids = torch.where(padding_mask, -1, ids)
        return ids


# =============================================================================
# ResidualTransformer: history_embed → next part codes (MoMask 원본 방식)
# =============================================================================

class PartResidualTransformer(nn.Module):
    """
    MoMask ResidualTransformer 원본 방식.

    입력: 이전 part embedding 누적합 (연속 벡터)
    출력: 현재 part token IDs (CE classification)

    MoMask 원본과의 차이:
      - q_emb (quantizer level embedding) 대신 part_emb (part type embedding)
      - 학습: 모든 위치에서 CE loss (mask 없이, 전체 예측)
      - 생성: 1-shot (이전 part가 다 보이니까)
    """

    def __init__(self, code_dim=512, latent_dim=384, ff_size=1024,
                 num_layers=8, num_heads=6, dropout=0.1,
                 cond_dim=1024, cond_drop_prob=0.1,
                 num_tokens=192, **kwargs):
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_drop_prob = cond_drop_prob
        self.num_tokens = num_tokens
        self.pad_id = num_tokens

        # MoMask ResidualTransformer: 입력이 continuous embedding
        self.input_process = InputProcess(code_dim, latent_dim)
        self.position_enc = PositionalEncoding(latent_dim, dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=num_heads,
            dim_feedforward=ff_size, dropout=dropout,
            activation='gelu', batch_first=False)
        self.seqTransEncoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        self.cond_emb = nn.Linear(cond_dim, latent_dim)

        # MoMask: OutputProcess (code_dim) + projection → logits
        self.output_process = OutputProcess(code_dim, latent_dim)
        # projection: code_dim → num_tokens (codebook size)
        self.output_proj = nn.Linear(code_dim, num_tokens)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def mask_cond(self, cond, force_mask=False):
        bs, d = cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_drop_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_drop_prob).view(bs, 1)
            return cond * (1. - mask)
        return cond

    def trans_forward(self, history_embed, cond, padding_mask, force_mask=False):
        """
        MoMask ResidualTransformer.trans_forward 방식.

        :param history_embed: (B, T, code_dim) 이전 part embedding 누적합
        :param cond: (B, cond_dim) text condition
        :param padding_mask: (B, T) True=pad
        """
        cond = self.mask_cond(cond, force_mask=force_mask)
        x = self.input_process(history_embed)  # (T, B, latent_dim)
        cond = self.cond_emb(cond).unsqueeze(0)  # (1, B, latent_dim)
        x = self.position_enc(x)
        xseq = torch.cat([cond, x], dim=0)  # (T+1, B, latent_dim)
        padding_mask = torch.cat([torch.zeros_like(padding_mask[:, 0:1]), padding_mask], dim=1)
        output = self.seqTransEncoder(xseq, src_key_padding_mask=padding_mask)[1:]  # (T, B, latent_dim)
        code_out = self.output_process(output)  # (B, code_dim, T)
        logits = self.output_proj(code_out.permute(0, 2, 1))  # (B, T, num_tokens)
        return logits.permute(0, 2, 1)  # (B, num_tokens, T)

    def forward(self, history_embed, target_ids, cond_vector, m_lens):
        """
        학습: history_embed(연속) → 현재 part의 token IDs 예측.

        :param history_embed: (B, T, code_dim) 이전 part embeddings 합
        :param target_ids: (B, T) 현재 part GT token IDs
        :param cond_vector: (B, cond_dim) text condition
        :param m_lens: (B,)
        """
        bs, ntokens = target_ids.shape
        non_pad_mask = lengths_to_mask(m_lens, ntokens)
        target_ids = torch.where(non_pad_mask, target_ids, self.pad_id)

        padding_mask = ~non_pad_mask
        logits = self.trans_forward(history_embed, cond_vector, padding_mask)
        ce_loss, pred_id, acc = cal_performance(logits, target_ids, ignore_index=self.pad_id, smoothing=0.1)
        return ce_loss, pred_id, acc

    def forward_with_cond_scale(self, history_embed, cond_vector, padding_mask, cond_scale=3):
        logits = self.trans_forward(history_embed, cond_vector, padding_mask)
        if cond_scale == 1:
            return logits
        aux_logits = self.trans_forward(history_embed, cond_vector, padding_mask, force_mask=True)
        return aux_logits + (logits - aux_logits) * cond_scale

    @torch.no_grad()
    def generate(self, history_embed, cond_vector, m_lens, cond_scale=4,
                 temperature=1, topk_filter_thres=0.9):
        """1-shot: 이전 part가 다 보이니까 한 번에 예측."""
        padding_mask = ~lengths_to_mask(m_lens, history_embed.shape[1])

        logits = self.forward_with_cond_scale(
            history_embed, cond_vector, padding_mask, cond_scale=cond_scale)
        logits = logits.permute(0, 2, 1)  # (B, T, num_tokens)
        filtered = top_k(logits, topk_filter_thres, dim=-1)
        probs = F.softmax(filtered / temperature, dim=-1)
        pred_ids = Categorical(probs).sample()  # (B, T)
        pred_ids = torch.where(padding_mask, -1, pred_ids)
        return pred_ids