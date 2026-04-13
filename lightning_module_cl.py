"""
PyTorch Lightning module for HoT-QFormer AE + Contrastive Learning.

Key additions over original lightning_module.py:
  - Frozen mBart encoder for text feature extraction
  - Joint AE + contrastive training
  - Warm-start from existing AE checkpoint
  - Text features from SOKE's dataloader batch['text']

Batch format from SOKE dataloader (stage="vae", H2SMotionDatasetVQ):
  {
    "motion":  (B, T, 133)  - padded SMPL-X params, normalized
    "length":  list[int]    - actual lengths per sample
    "src":     list[str]    - dataset source ("how2sign", "csl", "phoenix")
    "text":    list[str]    - actual text captions (en/zh/de)
    "name":    list[str]    - sample names
  }

⚠ IMPORTANT: For precomputed text features, run precompute_text_features.py first.
   Otherwise, mBart will run live during training (slower but no setup needed).
"""

import os
import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Optional

from hot_qformer_ae_cl import HoTQFormerAE_CL, HoTQFormerCLLoss, load_ae_pretrained


class TextEncoder(nn.Module):
    """Frozen mBart encoder wrapper.
    
    Handles mixed-language batches (en/zh/de) by encoding per-language groups.
    The mBart model should be the vocab-reduced version from SOKE:
        deps/mbart-h2s-csl-phoenix (vocab_size=19011)
    """
    SRC_TO_LANG = {
        'how2sign': 'en_XX',
        'csl': 'zh_CN',
        'phoenix': 'de_DE',
    }
    
    def __init__(self, mbart_path: str, max_text_len: int = 128, freeze: bool = True):
        super().__init__()
        from transformers import MBartModel, MBartTokenizer
        
        self.max_text_len = max_text_len
        self.mbart = MBartModel.from_pretrained(mbart_path)
        self.tokenizer = MBartTokenizer.from_pretrained(mbart_path, legacy=True)
        
        # SOKE's mbart has reduced vocab (19011). Resize embeddings if tokenizer is larger.
        if len(self.tokenizer) > self.mbart.config.vocab_size:
            self.mbart.resize_token_embeddings(len(self.tokenizer))
        
        self.hidden_size = self.mbart.config.d_model  # 1024
        
        if freeze:
            self.mbart.eval()
            for p in self.mbart.parameters():
                p.requires_grad = False
    
    @torch.no_grad()
    def forward(self, texts: list, srcs: list = None) -> torch.Tensor:
        """
        Args:
            texts: list[str] of B text captions
            srcs:  list[str] of B dataset sources ("how2sign", "csl", "phoenix")
                   If None, defaults to "how2sign" (English)
        Returns:
            text_features: (B, S_max, 1024) encoder hidden states, zero-padded
        """
        if srcs is None:
            srcs = ['how2sign'] * len(texts)
        
        device = next(self.mbart.parameters()).device
        B = len(texts)
        
        # Group by language for correct tokenization
        lang_groups = {}
        for i, (text, src) in enumerate(zip(texts, srcs)):
            lang = self.SRC_TO_LANG.get(src, 'en_XX')
            if lang not in lang_groups:
                lang_groups[lang] = []
            lang_groups[lang].append((i, text))
        
        # Encode each language group
        all_features = [None] * B
        max_len = 0
        
        for lang, items in lang_groups.items():
            indices, group_texts = zip(*items)
            self.tokenizer.src_lang = lang
            
            encoded = self.tokenizer(
                list(group_texts),
                padding=True,
                truncation=True,
                max_length=self.max_text_len,
                return_tensors='pt',
            )
            
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            
            outputs = self.mbart.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            for j, idx in enumerate(indices):
                all_features[idx] = outputs.last_hidden_state[j]  # (S_j, 1024)
                max_len = max(max_len, all_features[idx].shape[0])
        
        # Pad to max length and stack
        padded = torch.zeros(B, max_len, self.hidden_size, device=device)
        for i, feat in enumerate(all_features):
            padded[i, :feat.shape[0]] = feat
        
        return padded


class PrecomputedTextEncoder(nn.Module):
    """Alternative: load precomputed mBart features from disk.
    
    Expects a dict mapping sample_name → (S, 1024) tensor,
    stored as a .pt file: {name: tensor, ...}
    
    This avoids running mBart during training entirely.
    """
    def __init__(self, cache_path: str):
        super().__init__()
        print(f"[PrecomputedTextEncoder] Loading from {cache_path}")
        self.cache = torch.load(cache_path, map_location='cpu', weights_only=False)
        self.hidden_size = 1024
        # Get a sample to verify shape
        sample_key = next(iter(self.cache))
        sample_val = self.cache[sample_key]
        print(f"  Loaded {len(self.cache)} samples, shape: {sample_val.shape}")
    
    def forward(self, names: list, device: torch.device) -> torch.Tensor:
        """
        Args:
            names: list[str] sample names to look up
            device: target device
        Returns:
            text_features: (B, S, 1024) padded to max length in batch
        """
        features = [self.cache[n] for n in names]
        max_len = max(f.shape[0] for f in features)
        
        # Pad to max length
        padded = torch.zeros(len(features), max_len, self.hidden_size)
        for i, f in enumerate(features):
            padded[i, :f.shape[0]] = f
        
        return padded.to(device)


class HoTQFormerCL_LitModule(pl.LightningModule):
    """Lightning wrapper for AE + Contrastive Learning training."""
    
    def __init__(
        self,
        cfg,
        datamodule=None,
        # Model params
        motion_dim: int = 133,
        embed_dim: int = 256,
        num_queries: int = 32,
        enc_depth: int = 4,
        qformer_depth: int = 4,
        dec_depth: int = 4,
        num_heads: int = 8,
        max_seq_len: int = 400,
        mlp_ratio: float = 4.,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.1,
        # Text params
        text_dim: int = 1024,
        proj_dim: int = 512,
        cl_temperature: float = 0.07,
        mbart_path: str = 'deps/mbart-h2s-csl-phoenix',
        text_cache_path: Optional[str] = None,  # if set, use precomputed features
        # Loss params
        lambda_rec: float = 1.0,
        lambda_vel: float = 0.5,
        lambda_cl: float = 0.1,
        lambda_latent: float = 0.0,
        recons_loss: str = 'l1_smooth',
        # Warm start
        ae_checkpoint: Optional[str] = None,
        freeze_ae_epochs: int = 0,
        # CL warmup
        cl_warmup_epochs: int = 30,   # linearly ramp λ_cl from 0 to lambda_cl over this many epochs
        cl_lambda_start: float = 0.01,  # starting λ_cl
        # Optimizer
        lr: float = 2e-4,
        lr_proj: float = 1e-3,  # higher LR for new projection heads
        weight_decay: float = 0.0,
        betas: tuple = (0.9, 0.99),
        lr_min: float = 1e-6,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['datamodule', 'cfg'])
        self.cfg = cfg
        self.datamodule = datamodule
        
        # ---- Build AE + CL model ----
        self.model = HoTQFormerAE_CL(
            motion_dim=motion_dim, embed_dim=embed_dim,
            num_queries=num_queries,
            enc_depth=enc_depth, enc_num_heads=num_heads,
            qformer_depth=qformer_depth, qformer_num_heads=num_heads,
            dec_depth=dec_depth, dec_num_heads=num_heads,
            max_seq_len=max_seq_len, mlp_ratio=mlp_ratio,
            drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            text_dim=text_dim, proj_dim=proj_dim,
            cl_temperature=cl_temperature,
        )
        
        # ---- Warm-start from AE checkpoint ----
        if ae_checkpoint and os.path.exists(ae_checkpoint):
            load_ae_pretrained(self.model, ae_checkpoint, strict=False)
        
        # ---- Text encoder (bypass nn.Module registration to exclude from params/checkpoints) ----
        if text_cache_path and os.path.exists(text_cache_path):
            _te = PrecomputedTextEncoder(text_cache_path)
            self.use_precomputed = True
        else:
            _te = TextEncoder(mbart_path, freeze=True)
            self.use_precomputed = False
        # Store without nn.Module registration — won't appear in parameters() or state_dict()
        object.__setattr__(self, '_text_encoder', _te)
        
        # ---- Loss ----
        self.loss_fn = HoTQFormerCLLoss(
            lambda_rec=lambda_rec, lambda_vel=lambda_vel,
            lambda_cl=lambda_cl, lambda_latent=lambda_latent,
            recons_loss=recons_loss,
        )

    def setup(self, stage=None):
        """Move text encoder to GPU once (not tracked by Lightning)."""
        if hasattr(self._text_encoder, 'mbart'):
            self._text_encoder.mbart.to(self.device)
            print(f"[TextEncoder] Moved to {self.device}, "
                  f"frozen={not any(p.requires_grad for p in self._text_encoder.mbart.parameters())}")

    def _get_text_features(self, batch):
        """Extract text features from batch.
        
        H2SMotionDatasetVQ (vae stage) returns actual text captions in batch['text'].
        This works for all three datasets: how2sign (en), csl-daily (zh), phoenix (de).
        """
        texts = batch.get('text', None)
        
        if texts is None or (isinstance(texts, list) and texts[0] is None):
            return None
        
        if self.use_precomputed:
            names = batch.get('name', [])
            return self._text_encoder(names, self.device)
        else:
            srcs = batch.get('src', None)
            return self._text_encoder(texts, srcs=srcs)

    def _get_lambda_cl(self):
        """Linearly ramp λ_cl from cl_lambda_start to lambda_cl over cl_warmup_epochs."""
        warmup = self.hparams.cl_warmup_epochs
        if warmup <= 0 or self.current_epoch >= warmup:
            return self.hparams.lambda_cl
        t = self.current_epoch / warmup
        return self.hparams.cl_lambda_start + t * (self.hparams.lambda_cl - self.hparams.cl_lambda_start)

    def _shared_step(self, batch, stage='train'):
        motion = batch['motion']       # (B, T, 133)
        lengths = batch['length']      # list[int]
        
        # Get text features
        text_features = self._get_text_features(batch)
        
        # Dynamic λ_cl warmup
        current_lambda_cl = self._get_lambda_cl()
        self.loss_fn.lambda_cl = current_lambda_cl
        if stage == 'train':
            self.log('train/lambda_cl', current_lambda_cl, batch_size=motion.shape[0])
        
        # Check if AE should be frozen (warm-start projection heads first)
        if (self.hparams.freeze_ae_epochs > 0 and 
            self.current_epoch < self.hparams.freeze_ae_epochs and
            stage == 'train'):
            # Only compute contrastive loss, skip recon
            with torch.no_grad():
                latent = self.model.encode(motion, lengths)
            pose_emb = self.model.get_pose_embedding(latent)
            text_emb = self.model.get_text_embedding(text_features)
            cl_loss = self.model.contrastive_loss(pose_emb, text_emb)
            
            self.log(f'{stage}/loss', cl_loss, prog_bar=True,
                     batch_size=motion.shape[0], sync_dist=True)
            self.log(f'{stage}/loss_cl', cl_loss,
                     batch_size=motion.shape[0], sync_dist=True)
            return cl_loss
        
        # Full forward
        outputs = self.model(motion, lengths, text_features=text_features)
        
        # Loss
        losses = self.loss_fn(outputs, motion, lengths)
        
        # Logging
        for k, v in losses.items():
            self.log(f'{stage}/{k}', v, prog_bar=(k == 'loss'),
                     batch_size=motion.shape[0], sync_dist=True)
        
        # Extra logs
        if stage == 'train':
            latent = outputs['latent']
            self.log(f'{stage}/latent_mean', latent.mean(), batch_size=motion.shape[0])
            self.log(f'{stage}/latent_std', latent.std(), batch_size=motion.shape[0])
            self.log(f'{stage}/logit_scale', self.model.logit_scale.exp().item(),
                     batch_size=motion.shape[0])
            
            # Contrastive accuracy (how often correct pair has highest similarity)
            if 'pose_emb' in outputs:
                with torch.no_grad():
                    sim = outputs['pose_emb'] @ outputs['text_emb'].t()
                    acc = (sim.argmax(dim=1) == torch.arange(sim.shape[0], device=sim.device)).float().mean()
                self.log(f'{stage}/cl_acc', acc, batch_size=motion.shape[0])
        
        return losses['loss']

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, stage='train')

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, stage='val')

    def configure_optimizers(self):
        # Separate param groups: lower LR for pretrained AE, higher for new proj heads
        ae_params = []
        proj_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'proj_head' in name or 'logit_scale' in name:
                proj_params.append(param)
            else:
                ae_params.append(param)
        
        param_groups = [
            {'params': ae_params, 'lr': self.hparams.lr},
            {'params': proj_params, 'lr': self.hparams.lr_proj},
        ]
        
        optimizer = torch.optim.AdamW(
            param_groups,
            betas=self.hparams.betas,
            weight_decay=self.hparams.weight_decay,
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg.TRAIN.END_EPOCH,
            eta_min=self.hparams.lr_min,
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'},
        }

    @torch.no_grad()
    def get_all_embeddings(self, dataloader):
        """Extract all pose/text embeddings for evaluation (retrieval metrics)."""
        self.eval()
        all_pose, all_text, all_names = [], [], []
        
        for batch in dataloader:
            motion = batch['motion'].to(self.device)
            lengths = batch['length']
            text_features = self._get_text_features(batch)
            
            latent = self.model.encode(motion, lengths)
            pose_emb = self.model.get_pose_embedding(latent)
            
            if text_features is not None:
                text_emb = self.model.get_text_embedding(text_features)
                all_text.append(text_emb.cpu())
            
            all_pose.append(pose_emb.cpu())
            all_names.extend(batch.get('name', []))
        
        result = {'pose_emb': torch.cat(all_pose, dim=0)}
        if all_text:
            result['text_emb'] = torch.cat(all_text, dim=0)
        result['names'] = all_names
        return result