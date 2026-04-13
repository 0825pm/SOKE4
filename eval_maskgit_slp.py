"""
eval_maskgit_slp.py — Full evaluation on val/test set

Computes on ALL samples (no --num_samples limit):
  - Token accuracy (body, lhand, rhand, avg)
  - MPJPE (overall, body, lhand, rhand)
  - feat_rmse
  - AIT (Average Inference Time per sample)

Supports both v1 and v2 via --version flag.

Usage:
    # v1
    python eval_maskgit_slp.py \
        --checkpoint experiments/mgpt/MaskGIT_SLP/checkpoints/last.ckpt \
        --cfg configs/maskgit_slp.yaml \
        --splits val --version v1 --gpu 0 --nodebug

    # v2
    python eval_maskgit_slp.py \
        --checkpoint experiments/mgpt/MaskGIT_SLP_v2/checkpoints/last.ckpt \
        --cfg configs/maskgit_slp_v2.yaml \
        --splits val --version v2 --gpu 0 --nodebug
"""

import os, sys, argparse, json, math, time, numpy as np, torch, pytorch_lightning as pl
from tqdm import tqdm
from collections import defaultdict

_orig_load = torch.load
def _patched_load(*a, **kw):
    kw.setdefault('weights_only', False)
    return _orig_load(*a, **kw)
torch.load = _patched_load

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--checkpoint', type=str, required=True)
parser.add_argument('--output', type=str, default='eval_results')
parser.add_argument('--splits', type=str, default='val')
parser.add_argument('--version', type=str, default='v1', choices=['v1', 'v2'])
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--num_steps', type=int, default=10)
parser.add_argument('--guidance', type=float, default=0.0)
parser.add_argument('--temperature', type=float, default=1.0)
parser.add_argument('--batch_eval', action='store_true', help='Skip per-sample print for speed')
custom_args, remaining = parser.parse_known_args()
os.environ['CUDA_VISIBLE_DEVICES'] = str(custom_args.gpu)
sys.argv = [sys.argv[0]] + remaining

from mGPT.config import parse_args
from mGPT.data.build_data import build_data
from mGPT.data.humanml.dataset_t2m_cb import Text2MotionDatasetCB
from mGPT.data.utils import humanml3d_collate
from mGPT.models.build_model import build_model
from mGPT.utils.load_checkpoint import load_pretrained_vae


# ═══════════════════════════════════════════════════════════
# VQ-VAE Decoder (same as vis script)
# ═══════════════════════════════════════════════════════════
class VQDecoder:
    def __init__(self, cfg, device):
        self.device = device
        dm = build_data(cfg)
        soke = build_model(cfg, dm)
        if hasattr(soke, 'motion_vae'):
            soke.vae = soke.motion_vae
        load_pretrained_vae(cfg, soke)
        self.body_vae = soke.vae.eval().to(device)
        self.lhand_vae = soke.hand_vae.eval().to(device)
        self.rhand_vae = soke.rhand_vae.eval().to(device)
        for v in [self.body_vae, self.lhand_vae, self.rhand_vae]:
            for p in v.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def decode(self, body_codes, lhand_codes, rhand_codes):
        body_motion = self.body_vae.decode(body_codes)
        lhand_motion = self.lhand_vae.decode(lhand_codes)
        rhand_motion = self.rhand_vae.decode(rhand_codes)
        return torch.cat([
            body_motion[:, :, :30], lhand_motion, rhand_motion, body_motion[:, :, 30:],
        ], dim=-1)


# ═══════════════════════════════════════════════════════════
# feats2joints
# ═══════════════════════════════════════════════════════════
@torch.no_grad()
def feats2joints(feat, mean, std, dev):
    from mGPT.utils.human_models import get_coord
    feat = feat * std.to(dev) + mean.to(dev)
    B, T = feat.shape[:2]
    z = torch.zeros(B, T, 36, device=dev)
    sp = torch.tensor([[-0.07284723,0.1795129,-0.27608207,0.135155,0.10748172,
        0.16037364,-0.01616933,-0.03450319,0.01369138,0.01108842]]).to(dev).expand(B*T,-1)
    f = torch.cat([z, feat], -1).view(B*T, -1)
    _, joints = get_coord(root_pose=f[...,:3], body_pose=f[...,3:66], lhand_pose=f[...,66:111],
                          rhand_pose=f[...,111:156], jaw_pose=f[...,156:159], shape=sp, expr=f[...,159:169])
    return joints.view(B, T, -1, 3)


def norm_src(s):
    s = (s or 'unknown').lower()
    if 'how2sign' in s: return 'how2sign'
    elif 'csl' in s: return 'csl'
    elif 'phoenix' in s: return 'phoenix'
    return s


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════
def main():
    cfg = parse_args(phase="test")
    cfg.TRAIN.STAGE = "lm_pretrain"
    pl.seed_everything(1234)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    splits = [s.strip() for s in custom_args.splits.split(',')]
    os.makedirs(custom_args.output, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  MaskGIT SLP Evaluation ({custom_args.version})")
    print(f"{'='*60}")

    # ── 1. Load model ──
    print(f"\n[1/4] Loading MaskGIT ({custom_args.version})...")
    if custom_args.version == 'v2':
        from maskgit_slp_v2 import MaskGITv2Lightning as ModelClass
    else:
        from maskgit_slp import MaskGITLightning as ModelClass

    maskgit = ModelClass.load_from_checkpoint(
        custom_args.checkpoint, cfg=cfg, map_location=device)
    maskgit.eval().to(device)

    n_params = sum(p.numel() for p in maskgit.parameters())
    n_trainable = sum(p.numel() for p in maskgit.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,} (trainable: {n_trainable:,})")

    # ── 2. Load VQ-VAE ──
    print("\n[2/4] Loading VQ-VAE decoders...")
    orig_stage = cfg.TRAIN.STAGE
    cfg.TRAIN.STAGE = "vae"
    vq_decoder = VQDecoder(cfg, device)
    cfg.TRAIN.STAGE = orig_stage

    # ── 3. Mean/std + feats2joints ──
    print("\n[3/4] Loading mean/std...")
    mean = torch.load(cfg.DATASET.H2S.MEAN_PATH, map_location=device)
    std = torch.load(cfg.DATASET.H2S.STD_PATH, map_location=device)
    mean = mean[(3+3*11):]; mean = torch.cat([mean[:-20], mean[-10:]])
    std = std[(3+3*11):]; std = torch.cat([std[:-20], std[-10:]])

    has_f2j = False
    try:
        feats2joints(torch.zeros(1, 4, 133, device=device), mean, std, device)
        has_f2j = True
        print("  feats2joints: OK")
    except Exception as e:
        print(f"  feats2joints: N/A ({e})")

    # ── 4. GPU warm-up ──
    print("\n[4/4] GPU warm-up...")
    with torch.no_grad():
        for _ in range(10):
            maskgit.generate(texts=["warm up"], src=["phoenix"], lengths=[20],
                             num_steps=custom_args.num_steps,
                             cfg_scale=custom_args.guidance,
                             temperature=custom_args.temperature)
        torch.cuda.synchronize()
    print("  Done.")

    # ── Evaluate ──
    dm = build_data(cfg)
    hp = dm.hparams

    for split in splits:
        print(f"\n{'='*60}")
        print(f"  Evaluating: {split.upper()}")
        print(f"{'='*60}")

        cb_dataset = Text2MotionDatasetCB(
            data_root=hp.data_root, split=split,
            mean=hp.mean, std=hp.std,
            dataset_name=hp.dataset_name,
            max_motion_length=hp.max_motion_length,
            min_motion_length=hp.min_motion_length,
            unit_length=hp.unit_length,
            stage='lm_pretrain',
            code_path=hp.code_path,
            task_path=hp.get('task_path', None),
            std_text=hp.get('std_text', False),
            csl_root=hp.get('csl_root', None),
            phoenix_root=hp.get('phoenix_root', None),
        )
        print(f"  Samples: {len(cb_dataset)}")

        # Per-dataset accumulators
        metrics_all = []
        per_src = defaultdict(list)

        for idx in tqdm(range(len(cb_dataset)), desc=f"Eval {split}"):
            try:
                sample = cb_dataset[idx]
                text = sample[0]
                gt_tokens = sample[1]
                tok_len = sample[2]
                name = sample[3]
                src = norm_src(sample[9])
            except Exception:
                continue

            gt_body = gt_tokens[:tok_len, 0].unsqueeze(0).to(device)
            gt_lhand = gt_tokens[:tok_len, 1].unsqueeze(0).to(device)
            gt_rhand = gt_tokens[:tok_len, 2].unsqueeze(0).to(device)

            # Generate with timing
            with torch.no_grad():
                torch.cuda.synchronize()
                t0 = time.time()
                pred_body, pred_lhand, pred_rhand = maskgit.generate(
                    texts=[text], src=[src], lengths=[tok_len],
                    num_steps=custom_args.num_steps,
                    cfg_scale=custom_args.guidance,
                    temperature=custom_args.temperature,
                )
                torch.cuda.synchronize()
                t1 = time.time()
                inference_time = t1 - t0

            pred_body = pred_body[:, :tok_len]
            pred_lhand = pred_lhand[:, :tok_len]
            pred_rhand = pred_rhand[:, :tok_len]

            # Token accuracy
            acc_body = (pred_body == gt_body).float().mean().item()
            acc_lhand = (pred_lhand == gt_lhand).float().mean().item()
            acc_rhand = (pred_rhand == gt_rhand).float().mean().item()
            acc_avg = (acc_body + acc_lhand + acc_rhand) / 3

            met = {
                'name': name, 'src': src, 'tok_len': tok_len,
                'inference_time': round(inference_time, 4),
                'acc_body': round(acc_body, 4),
                'acc_lhand': round(acc_lhand, 4),
                'acc_rhand': round(acc_rhand, 4),
                'acc_avg': round(acc_avg, 4),
            }

            # Decode + MPJPE
            if has_f2j:
                try:
                    with torch.no_grad():
                        gt_motion = vq_decoder.decode(gt_body, gt_lhand, gt_rhand)
                        pred_motion = vq_decoder.decode(pred_body, pred_lhand, pred_rhand)

                    min_len = min(gt_motion.shape[1], pred_motion.shape[1])

                    # feat_rmse
                    gt_np = gt_motion[0, :min_len].cpu().numpy()
                    pred_np = pred_motion[0, :min_len].cpu().numpy()
                    met['feat_rmse'] = round(float(np.sqrt(((gt_np - pred_np)**2).mean())), 4)

                    # MPJPE
                    gt_j = feats2joints(gt_motion[:, :min_len], mean, std, device)[0].cpu().numpy() * 2.0
                    pred_j = feats2joints(pred_motion[:, :min_len], mean, std, device)[0].cpu().numpy() * 2.0
                    d = np.sqrt(((gt_j - pred_j)**2).sum(-1))
                    met['mpjpe'] = round(float(d.mean()), 4)

                    J = gt_j.shape[1]
                    if J >= 55:
                        body_idx = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
                        met['mpjpe_body'] = round(float(d[:, body_idx].mean()), 4)
                        met['mpjpe_lhand'] = round(float(d[:, 25:40].mean()), 4)
                        met['mpjpe_rhand'] = round(float(d[:, 40:55].mean()), 4)
                except Exception:
                    pass

            metrics_all.append(met)
            per_src[src].append(met)

            if not custom_args.batch_eval and idx % 100 == 0:
                print(f"    [{idx}/{len(cb_dataset)}] acc={acc_avg:.3f} "
                      f"time={inference_time:.3f}s"
                      + (f" mpjpe={met.get('mpjpe', 'N/A')}" if 'mpjpe' in met else ''))

        # ── Summary ──
        def summarize(metrics, label=""):
            n = len(metrics)
            if n == 0:
                return
            print(f"\n  {label} ({n} samples)")
            print(f"  {'─'*50}")
            print(f"  acc_avg:     {np.mean([m['acc_avg'] for m in metrics]):.4f}")
            print(f"  acc_body:    {np.mean([m['acc_body'] for m in metrics]):.4f}")
            print(f"  acc_lhand:   {np.mean([m['acc_lhand'] for m in metrics]):.4f}")
            print(f"  acc_rhand:   {np.mean([m['acc_rhand'] for m in metrics]):.4f}")

            ait = [m['inference_time'] for m in metrics]
            print(f"  AIT:         {np.mean(ait):.4f}s ± {np.std(ait):.4f}s")
            print(f"  AIT_median:  {np.median(ait):.4f}s")

            fr = [m['feat_rmse'] for m in metrics if 'feat_rmse' in m]
            if fr:
                print(f"  feat_rmse:   {np.mean(fr):.4f}")

            mp = [m['mpjpe'] for m in metrics if 'mpjpe' in m]
            if mp:
                print(f"  MPJPE:       {np.mean(mp):.4f}")
                mb = [m['mpjpe_body'] for m in metrics if 'mpjpe_body' in m]
                ml = [m['mpjpe_lhand'] for m in metrics if 'mpjpe_lhand' in m]
                mr = [m['mpjpe_rhand'] for m in metrics if 'mpjpe_rhand' in m]
                if mb: print(f"  MPJPE_body:  {np.mean(mb):.4f}")
                if ml: print(f"  MPJPE_lhand: {np.mean(ml):.4f}")
                if mr: print(f"  MPJPE_rhand: {np.mean(mr):.4f}")

        print(f"\n{'='*60}")
        print(f"  Results: {split.upper()}")
        print(f"{'='*60}")

        summarize(metrics_all, f"OVERALL {split}")
        for src_name in sorted(per_src.keys()):
            summarize(per_src[src_name], f"{src_name}")

        # ── Save ──
        out_path = os.path.join(custom_args.output, f"eval_{split}_{custom_args.version}.json")
        results = {
            'config': {
                'checkpoint': custom_args.checkpoint,
                'version': custom_args.version,
                'split': split,
                'num_steps': custom_args.num_steps,
                'guidance': custom_args.guidance,
                'temperature': custom_args.temperature,
                'n_params': n_params,
                'n_trainable': n_trainable,
            },
            'summary': {
                'n_samples': len(metrics_all),
                'acc_avg': round(np.mean([m['acc_avg'] for m in metrics_all]), 4),
                'acc_body': round(np.mean([m['acc_body'] for m in metrics_all]), 4),
                'acc_lhand': round(np.mean([m['acc_lhand'] for m in metrics_all]), 4),
                'acc_rhand': round(np.mean([m['acc_rhand'] for m in metrics_all]), 4),
                'AIT_mean': round(np.mean([m['inference_time'] for m in metrics_all]), 4),
                'AIT_std': round(np.std([m['inference_time'] for m in metrics_all]), 4),
                'AIT_median': round(np.median([m['inference_time'] for m in metrics_all]), 4),
            },
            'per_sample': metrics_all,
        }

        # Add MPJPE to summary if available
        mp = [m['mpjpe'] for m in metrics_all if 'mpjpe' in m]
        if mp:
            results['summary']['MPJPE'] = round(np.mean(mp), 4)
            results['summary']['MPJPE_body'] = round(np.mean([m['mpjpe_body'] for m in metrics_all if 'mpjpe_body' in m]), 4)
            results['summary']['MPJPE_lhand'] = round(np.mean([m['mpjpe_lhand'] for m in metrics_all if 'mpjpe_lhand' in m]), 4)
            results['summary']['MPJPE_rhand'] = round(np.mean([m['mpjpe_rhand'] for m in metrics_all if 'mpjpe_rhand' in m]), 4)
            results['summary']['feat_rmse'] = round(np.mean([m['feat_rmse'] for m in metrics_all if 'feat_rmse' in m]), 4)

        # Per-dataset summary
        results['per_dataset'] = {}
        for src_name, src_metrics in per_src.items():
            ds_summary = {
                'n_samples': len(src_metrics),
                'acc_avg': round(np.mean([m['acc_avg'] for m in src_metrics]), 4),
                'AIT_mean': round(np.mean([m['inference_time'] for m in src_metrics]), 4),
            }
            ds_mp = [m['mpjpe'] for m in src_metrics if 'mpjpe' in m]
            if ds_mp:
                ds_summary['MPJPE'] = round(np.mean(ds_mp), 4)
            results['per_dataset'][src_name] = ds_summary

        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n  Saved: {out_path}")

    print(f"\n{'='*60}")
    print(f"  Evaluation complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
