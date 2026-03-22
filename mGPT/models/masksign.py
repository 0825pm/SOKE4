"""MaskSign PL Module: MoMask 3-stage (body→lhand→rhand)."""

import torch
import torch.nn.functional as F
from mGPT.config import instantiate_from_config
from mGPT.losses.mgpt import GPTLosses
from mGPT.models.base import BaseModel


class MaskSignModel(BaseModel):

    def __init__(self, cfg, datamodule, lm, motion_vae,
                 codebook_size=96, stage='masked_lm', debug=True,
                 condition='text', task='t2m', metrics_dict=['TM2TMetrics'],
                 **kwargs):
        self.save_hyperparameters(ignore='datamodule', logger=False)
        self.datamodule = datamodule
        super().__init__()

        if motion_vae is not None:
            self.vae = instantiate_from_config(motion_vae)
            lm['params']['motion_codebook_size'] = self.vae.code_num
        if kwargs.get('hand_vae_cfg'):
            self.hand_vae = instantiate_from_config(kwargs['hand_vae_cfg'])
            lm['params']['hand_codebook_size'] = self.hand_vae.code_num
        if kwargs.get('rhand_vae_cfg'):
            self.rhand_vae = instantiate_from_config(kwargs['rhand_vae_cfg'])
            lm['params']['rhand_codebook_size'] = self.rhand_vae.code_num
        for v in ['vae', 'hand_vae', 'rhand_vae']:
            if hasattr(self, v):
                getattr(self, v).training = False
                for p in getattr(self, v).parameters():
                    p.requires_grad = False

        self.lm = instantiate_from_config(lm)

        self._losses = torch.nn.ModuleDict({
            s: GPTLosses(cfg, self.hparams.stage, self.datamodule.njoints)
            for s in ["losses_train", "losses_test", "losses_val"]
        })
        self.feats2joints = datamodule.feats2joints

    def training_step(self, batch, batch_idx):
        out = self.lm(batch["text"], batch["motion"], batch["length"],
                       src=batch.get('src'), name=batch.get('name'))
        acc = (out['acc_body'] + out['acc_lhand'] + out['acc_rhand']) / 3.0
        self.log('train/loss', out['loss'], prog_bar=True, sync_dist=True)
        self.log('train/acc', acc, prog_bar=True, sync_dist=True)
        self.log('train/acc_body', out['acc_body'], sync_dist=True)
        self.log('train/acc_lhand', out['acc_lhand'], sync_dist=True)
        self.log('train/acc_rhand', out['acc_rhand'], sync_dist=True)
        return out['loss']

    @torch.no_grad()
    def val_accuracy_step(self, batch):
        out = self.lm(batch["text"], batch["motion"], batch["length"],
                       src=batch.get('src'), name=batch.get('name'))
        B = len(batch["text"])
        acc = (out['acc_body'] + out['acc_lhand'] + out['acc_rhand']) / 3.0
        self.log('val/loss', out['loss'], prog_bar=True, sync_dist=True, batch_size=B)
        self.log('val/acc', acc, prog_bar=True, sync_dist=True, batch_size=B)
        self.log('val/acc_body', out['acc_body'], sync_dist=True, batch_size=B)
        self.log('val/acc_lhand', out['acc_lhand'], sync_dist=True, batch_size=B)
        self.log('val/acc_rhand', out['acc_rhand'], sync_dist=True, batch_size=B)

    @torch.no_grad()
    def decode_tokens(self, body_tok, lhand_tok, rhand_tok):
        body_tok = body_tok.clamp(0, self.vae.code_num - 1)
        lhand_tok = lhand_tok.clamp(0, self.hand_vae.code_num - 1)
        rhand_tok = rhand_tok.clamp(0, self.rhand_vae.code_num - 1)
        bm = self.vae.decode(body_tok) if len(body_tok) > 1 else None
        lm_ = self.hand_vae.decode(lhand_tok) if len(lhand_tok) > 1 else None
        rm = self.rhand_vae.decode(rhand_tok) if len(rhand_tok) > 1 else None
        if bm is None: return None
        ml = min(bm.shape[1], lm_.shape[1] if lm_ is not None else 9999,
                 rm.shape[1] if rm is not None else 9999)
        br = bm[:, :ml]
        lr = lm_[:, :ml] if lm_ is not None else torch.zeros(1, ml, 45).to(br)
        rr = rm[:, :ml] if rm is not None else torch.zeros(1, ml, 45).to(br)
        return torch.cat([br[..., :30], lr, rr, br[..., 30:]], dim=-1)

    @torch.no_grad()
    def val_t2m_forward(self, batch):
        tokens_ref = batch["motion"]; texts = batch["text"]; lengths = batch["length"]
        B = tokens_ref.shape[0]; C = 133
        ref_list, ref_lens = [], []
        for i in range(B):
            L = lengths[i]
            f = self.decode_tokens(tokens_ref[i,:L,0].long(), tokens_ref[i,:L,1].long(), tokens_ref[i,:L,2].long())
            if f is not None: ref_list.append(f); ref_lens.append(f.shape[1])
            else: ref_list.append(torch.zeros(1,1,C).to(self.device)); ref_lens.append(1)
        max_len = max(ref_lens)
        feats_ref = torch.zeros(B, max_len, C).to(self.device)
        for i in range(B): feats_ref[i, :ref_lens[i]] = ref_list[i][0, :ref_lens[i]]
        gen = self.lm.generate_conditional(texts, lengths=lengths, stage='test',
                                            src=batch.get('src'), name=batch.get('name'))
        feats_rst = torch.zeros(B, max_len, C).to(self.device)
        rst_lens = ref_lens.copy()
        for i in range(B):
            f = self.decode_tokens(gen['outputs_tokens'][i], gen['outputs_tokens_hand'][i], gen['outputs_tokens_rhand'][i])
            if f is not None:
                L = min(f.shape[1], max_len); feats_rst[i, :L] = f[0, :L]; rst_lens[i] = L
        vr, jr = self.feats2joints(feats_ref); vs, js = self.feats2joints(feats_rst)
        return {"m_ref": self.datamodule.renorm4t2m(feats_ref), "m_rst": self.datamodule.renorm4t2m(feats_rst),
                "joints_ref": jr, "joints_rst": js, "vertices_ref": vr, "vertices_rst": vs,
                "length": ref_lens, "lengths_rst": rst_lens}

    def allsplit_step(self, split, batch, batch_idx):
        if split == 'train': return self.training_step(batch, batch_idx)
        if split == 'val':
            try: self.val_accuracy_step(batch)
            except Exception as e: print(f"[WARN] val: {e}")
            return torch.tensor(0.0)
        if split == 'test':
            rs = self.val_t2m_forward(batch)
            getattr(self.metrics, 'TM2TMetrics').update(
                feats_rst=rs["m_rst"], feats_ref=rs["m_ref"],
                joints_rst=rs["joints_rst"], joints_ref=rs["joints_ref"],
                vertices_rst=rs["vertices_rst"], vertices_ref=rs["vertices_ref"],
                lengths=batch['length'], lengths_rst=rs['lengths_rst'],
                split=split, src=batch.get('src', ['how2sign']*len(batch['text'])),
                name=batch.get('name', ['']*len(batch['text'])))
            return {}

    def validation_step(self, batch, batch_idx): return self.allsplit_step("val", batch, batch_idx)
    def test_step(self, batch, batch_idx): return self.allsplit_step("test", batch, batch_idx)

    def on_test_epoch_end(self):
        if 'TM2TMetrics' in self.hparams.metrics_dict:
            n2s = getattr(self.metrics.TM2TMetrics, 'name2scores', {})
            metrics = [f"{d}_DTW_MPJPE_PA_{p}" for d in ['how2sign','csl','phoenix'] for p in ['body','lhand','rhand']]
            scores, count = {m: 0 for m in metrics}, {m: 0 for m in metrics}
            for _, vd in n2s.items():
                for m in metrics:
                    if m in vd: scores[m] += vd[m]; count[m] += 1
            print("\n" + "="*60 + "\nDTW_MPJPE Metrics\n" + "="*60)
            for m in metrics:
                avg = scores[m] / max(count[m], 1)
                if isinstance(avg, torch.Tensor): avg = avg.item()
                print(f"  {m}: {avg:.4f}  (n={count[m]})")
            print("="*60)
        super().on_test_epoch_end()

    def configure_optimizers(self):
        all_params = (list(self.lm.body_transformer.parameters()) +
                      list(self.lm.lhand_transformer.parameters()) +
                      list(self.lm.rhand_transformer.parameters()) +
                      list(self.lm.body_code_emb.parameters()) +
                      list(self.lm.lhand_code_emb.parameters()) +
                      list(self.lm.src_proj.parameters()))
        groups = [{'params': all_params, 'lr': self.hparams.cfg.TRAIN.OPTIM.params.lr}]
        lora_p = self.lm.get_encoder_trainable_params()
        if lora_p:
            groups.append({'params': lora_p, 'lr': self.hparams.cfg.TRAIN.OPTIM.params.lr * 0.5})
        opt = torch.optim.AdamW(groups, betas=tuple(self.hparams.cfg.TRAIN.OPTIM.params.betas),
                                weight_decay=self.hparams.cfg.TRAIN.OPTIM.params.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams.cfg.TRAIN.END_EPOCH, eta_min=1e-6)
        return [opt], [sch]