"""
Seq2Seq Latent Generator Visualization

Usage:
    CUDA_VISIBLE_DEVICES=1 python vis_seq2seq.py \
        --cfg configs/generator_seq2seq.yaml \
        --checkpoint experiments/mgpt/SLG_Seq2Seq/checkpoints/last.ckpt \
        --output vis_seq2seq \
        --splits train,val,test \
        --datasets how2sign,csl,phoenix \
        --num_samples 3 \
        --nodebug
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
import pytorch_lightning as pl
from tqdm import tqdm
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


# =============================================================================
# Skeleton (same as vis_generator.py)
# =============================================================================

def get_connections(num_joints):
    upper_body = [
        (12, 15), (12, 13), (13, 16), (16, 18), (18, 20),
        (12, 14), (14, 17), (17, 19), (19, 21),
    ]
    hand_connections = []
    if num_joints >= 55:
        for finger in range(5):
            base = 25 + finger * 3
            hand_connections.extend([(20, base), (base, base+1), (base+1, base+2)])
        for finger in range(5):
            base = 40 + finger * 3
            hand_connections.extend([(21, base), (base, base+1), (base+1, base+2)])
    return [(i, j) for i, j in upper_body + hand_connections if i < num_joints and j < num_joints]

def normalize_to_root(joints, root_idx=12):
    root = joints[:, root_idx:root_idx+1, :] if len(joints.shape) == 3 else joints[root_idx:root_idx+1, :]
    return joints - root

def get_joint_colors():
    return {'body': '#2196F3', 'lhand': '#F44336', 'rhand': '#4CAF50'}

def get_valid_joint_indices(num_joints):
    return [12,13,14,15,16,17,18,19,20,21] + list(range(25, min(55, num_joints)))

POSE_SCALE = 2.0

# =============================================================================
# Video (shared bounds, text caption)
# =============================================================================

def save_comparison_video(gt_joints, gen_joints, save_path, title='', text_caption='', fps=20):
    seqs = [gt_joints, gen_joints]
    panel_titles = ['Ground Truth', 'Generated']
    T = min(s.shape[0] for s in seqs)
    J = gt_joints.shape[1]
    normalized_seqs = [normalize_to_root(s.copy(), 12) for s in seqs]

    valid_idx = get_valid_joint_indices(J)
    all_vx = np.concatenate([s[:, valid_idx, 0].flatten() for s in normalized_seqs])
    all_vy = np.concatenate([s[:, valid_idx, 1].flatten() for s in normalized_seqs])
    mx = max(all_vx.max()-all_vx.min(), all_vy.max()-all_vy.min()) * 1.3
    if mx < 0.01: mx = 1.0
    cx, cy = (all_vx.max()+all_vx.min())/2, (all_vy.max()+all_vy.min())/2
    shared_lim = ((cx-mx/2, cx+mx/2), (cy-mx/2, cy+mx/2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    if text_caption:
        w = text_caption[:120] + ('...' if len(text_caption) > 120 else '')
        fig.suptitle(f'{title}\n"{w}"', fontsize=9, style='italic')
    elif title:
        fig.suptitle(title, fontsize=10)

    for ax, pt in zip(axes, panel_titles):
        ax.set_xlim(shared_lim[0]); ax.set_ylim(shared_lim[1])
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(pt, fontsize=11, fontweight='bold')

    connections = get_connections(J)
    colors = get_joint_colors()
    all_lines, all_scatters = [], []
    ub_idx = [i for i in [12,13,14,15,16,17,18,19,20,21] if i < J]

    for ax in axes:
        lines = []
        for (i, j) in connections:
            c = colors['rhand'] if (i>=40 or j>=40) else (colors['lhand'] if (i>=25 or j>=25) else colors['body'])
            lw = 1.0 if (i>=25 or j>=25) else 1.5
            l, = ax.plot([], [], color=c, linewidth=lw, alpha=0.8)
            lines.append((l, i, j))
        all_lines.append(lines)
        all_scatters.append((
            ax.scatter([], [], c=colors['body'], s=10, zorder=5),
            ax.scatter([], [], c=colors['lhand'], s=5, zorder=5),
            ax.scatter([], [], c=colors['rhand'], s=5, zorder=5),
        ))
    plt.tight_layout()

    def update(frame):
        for seq, lines, (bs, ls, rs) in zip(normalized_seqs, all_lines, all_scatters):
            fd = seq[min(frame, len(seq)-1)]
            x, y = fd[:, 0], fd[:, 1]
            for (l, i, j) in lines: l.set_data([x[i], x[j]], [y[i], y[j]])
            bs.set_offsets(np.c_[x[ub_idx], y[ub_idx]])
            if J > 25: ls.set_offsets(np.c_[x[25:40], y[25:40]])
            if J > 40: rs.set_offsets(np.c_[x[40:55], y[40:55]])
        return []

    anim = FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=False)
    try:
        anim.save(save_path, writer=FFMpegWriter(fps=fps, bitrate=2000))
    except Exception as e:
        print(f"    FFMpeg error: {e}, trying GIF...")
        anim.save(save_path.replace('.mp4', '.gif'), writer='pillow', fps=min(fps, 10))
    plt.close(fig)

# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(gt_feats, gen_feats, gt_joints=None, gen_joints=None):
    m = {}
    m['feat_mse'] = float(((gt_feats - gen_feats)**2).mean())
    m['feat_rmse'] = float(np.sqrt(m['feat_mse']))
    m['feat_l1'] = float(np.abs(gt_feats - gen_feats).mean())
    D = gt_feats.shape[-1]
    if D == 133:
        m['feat_rmse_body']  = float(np.sqrt(((gt_feats[:,:30]-gen_feats[:,:30])**2).mean()))
        m['feat_rmse_lhand'] = float(np.sqrt(((gt_feats[:,30:75]-gen_feats[:,30:75])**2).mean()))
        m['feat_rmse_rhand'] = float(np.sqrt(((gt_feats[:,75:120]-gen_feats[:,75:120])**2).mean()))
    if gt_joints is not None and gen_joints is not None:
        ml = min(len(gt_joints), len(gen_joints))
        gt_j, gen_j = gt_joints[:ml], gen_joints[:ml]
        dist = np.sqrt(((gt_j-gen_j)**2).sum(-1))
        m['mpjpe'] = float(dist.mean())
        J = gt_j.shape[1]
        if J >= 55:
            m['mpjpe_body'] = float(dist[:,[12,13,14,15,16,17,18,19,20,21]].mean())
            m['mpjpe_lhand'] = float(dist[:,25:40].mean())
            m['mpjpe_rhand'] = float(dist[:,40:55].mean())
        m['vel_error'] = float(np.abs(np.diff(gt_j,axis=0)-np.diff(gen_j,axis=0)).mean())
        m['vel_ratio'] = float(np.abs(np.diff(gen_j,axis=0)).mean()/(np.abs(np.diff(gt_j,axis=0)).mean()+1e-8))
    return m

def normalize_source_name(src):
    s = src.lower() if src else 'unknown'
    if 'how2sign' in s or 'h2s' in s: return 'how2sign'
    elif 'csl' in s: return 'csl'
    elif 'phoenix' in s: return 'phoenix'
    return s

# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Seq2Seq Generator Vis', add_help=False)
    parser.add_argument('--num_samples', type=int, default=2)
    parser.add_argument('--output', type=str, default='vis_seq2seq')
    parser.add_argument('--fps', type=int, default=25)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--splits', type=str, default='val,test')
    parser.add_argument('--datasets', type=str, default='how2sign,csl,phoenix')
    parser.add_argument('--no_video', action='store_true')
    parser.add_argument('--gpu', type=int, default=0)
    custom_args, remaining = parser.parse_known_args()

    if custom_args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(custom_args.gpu)
    sys.argv = [sys.argv[0]] + remaining

    from mGPT.config import parse_args
    from mGPT.data.build_data import build_data
    from mGPT.data.humanml.dataset_t2m_token import Text2MotionDatasetToken
    from mGPT.data.utils import humanml3d_collate
    from torch.utils.data import DataLoader
    from sign_language_generator import TextMotionDataset
    from train_seq2seq_fast import Seq2SeqFastLit

    cfg = parse_args(phase="test")
    cfg.TRAIN.STAGE = "vae"
    output_dir = custom_args.output
    os.makedirs(output_dir, exist_ok=True)
    pl.seed_everything(cfg.SEED_VALUE if hasattr(cfg, 'SEED_VALUE') else 42)

    splits_to_process = [s.strip() for s in custom_args.splits.split(',')]
    datasets_to_process = [d.strip().lower() for d in custom_args.datasets.split(',')]

    print(f"\n{'='*70}")
    print("Seq2Seq Latent Generator Visualization")
    print(f"{'='*70}")
    print(f"Checkpoint: {custom_args.checkpoint}")
    print(f"Splits: {splits_to_process}, Datasets: {datasets_to_process}")

    # ---- DataModule ----
    print("\n[1/3] Loading datamodule...")
    datamodule = build_data(cfg, phase="test")
    feats2joints = datamodule.feats2joints if hasattr(datamodule, 'feats2joints') else None

    # ---- Model ----
    print("[2/3] Loading model...")
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = Seq2SeqFastLit.load_from_checkpoint(
        custom_args.checkpoint, cfg=cfg, map_location=device, weights_only=False,
    )
    model.eval().to(device)
    gen = model.model

    n_total = sum(p.numel() for p in gen.parameters())
    print(f"  Params: {n_total:,}, Device: {device}")

    # ---- Process ----
    print(f"\n[3/3] Processing...")
    all_metrics = []
    hparams = datamodule.hparams
    global_idx = 0

    for split in splits_to_process:
        print(f"\n{'='*60}\n{split.upper()}\n{'='*60}")
        try:
            base = Text2MotionDatasetToken(
                data_root=hparams.data_root, split=split, mean=hparams.mean, std=hparams.std,
                max_motion_length=hparams.max_motion_length, min_motion_length=hparams.min_motion_length,
                dataset_name=hparams.dataset_name, unit_length=hparams.unit_length,
                csl_root=hparams.csl_root, phoenix_root=hparams.get('phoenix_root', None),
            )
            dataset = TextMotionDataset(base)
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, collate_fn=humanml3d_collate)
        except Exception as e:
            print(f"  Skip {split}: {e}"); continue

        split_dir = os.path.join(output_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        collected = {ds: 0 for ds in datasets_to_process}
        target = custom_args.num_samples

        for batch in tqdm(loader, desc=split):
            if all(collected[ds] >= target for ds in datasets_to_process): break
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            texts = batch.get('text', [None])
            motion_gt = batch['motion']
            lengths = batch['length']
            srcs = batch.get('src', ['how2sign'])

            with torch.no_grad():
                for i in range(motion_gt.shape[0]):
                    if all(collected[ds] >= target for ds in datasets_to_process): break
                    length = lengths[i].item() if isinstance(lengths[i], torch.Tensor) else lengths[i]
                    text = texts[i]; src = srcs[i]
                    if text is None or length == 0: continue
                    src_key = normalize_source_name(src)
                    if src_key not in datasets_to_process or collected[src_key] >= target: continue

                    # Generate
                    gen_motions, pred_latent = gen.generate([text], [length], src=[src])
                    gen_motion = gen_motions[0]

                    # GT latent
                    gt_latent = gen.encode_motion(motion_gt[i:i+1, :length])

                    # Joints
                    has_joints = False; gt_j_np = gen_j_np = None
                    if feats2joints is not None:
                        try:
                            gt_r = feats2joints(motion_gt[i:i+1, :length].to(device))
                            gen_r = feats2joints(gen_motion.unsqueeze(0).to(device))
                            gt_j = (gt_r[-1] if isinstance(gt_r, tuple) else gt_r) * POSE_SCALE
                            gen_j = (gen_r[-1] if isinstance(gen_r, tuple) else gen_r) * POSE_SCALE
                            gt_j_np = gt_j.cpu().numpy(); gen_j_np = gen_j.cpu().numpy()
                            if gt_j_np.ndim == 4: gt_j_np = gt_j_np[0]; gen_j_np = gen_j_np[0]
                            has_joints = True
                        except Exception as e:
                            if global_idx == 0: print(f"    feats2joints failed: {e}")

                    # Metrics
                    gt_f = motion_gt[i, :length].cpu().numpy()
                    gen_f = gen_motion.cpu().numpy()
                    metrics = compute_metrics(gt_f, gen_f, gt_j_np, gen_j_np)
                    metrics['latent_l2'] = float((pred_latent[0] - gt_latent[0]).norm().item())
                    metrics['latent_cos'] = float(torch.nn.functional.cosine_similarity(
                        pred_latent[0].flatten().unsqueeze(0), gt_latent[0].flatten().unsqueeze(0)).item())
                    metrics['text'] = text; metrics['src'] = src_key
                    metrics['split'] = split; metrics['length'] = int(length)
                    all_metrics.append(metrics)

                    # Print
                    print(f"\n[{split}/{src_key}] {text[:80]}{'...' if len(text)>80 else ''}")
                    print(f"  Len: {length}, RMSE: {metrics['feat_rmse']:.6f}, "
                          f"Latent L2: {metrics['latent_l2']:.4f}, Cos: {metrics['latent_cos']:.4f}")
                    if has_joints and 'mpjpe' in metrics:
                        print(f"  MPJPE: {metrics['mpjpe']:.4f}")

                    # Video
                    if has_joints and not custom_args.no_video:
                        ds_dir = os.path.join(split_dir, src_key); os.makedirs(ds_dir, exist_ok=True)
                        safe = text[:40].replace('/','_').replace('\\','_').replace(' ','_')
                        vp = os.path.join(ds_dir, f'{collected[src_key]:03d}_{safe}.mp4')
                        save_comparison_video(gt_j_np, gen_j_np, vp, f'{split}/{src_key}', text, custom_args.fps)
                        print(f"  Saved: {vp}")

                    collected[src_key] += 1; global_idx += 1

        print(f"\n[{split}] Collected: {collected}")

    # ---- Summary ----
    print(f"\n{'='*70}\nSummary ({len(all_metrics)} samples)\n{'='*70}")
    if all_metrics:
        print(f"  Avg RMSE:      {np.mean([m['feat_rmse'] for m in all_metrics]):.6f}")
        print(f"  Avg Latent L2: {np.mean([m['latent_l2'] for m in all_metrics]):.4f}")
        print(f"  Avg Latent Cos:{np.mean([m['latent_cos'] for m in all_metrics]):.4f}")
        if 'mpjpe' in all_metrics[0]:
            print(f"  Avg MPJPE:     {np.mean([m['mpjpe'] for m in all_metrics]):.4f}")

        for split in splits_to_process:
            sm = [m for m in all_metrics if m['split'] == split]
            if not sm: continue
            print(f"\n[{split.upper()}] ({len(sm)} samples)")
            for ds in datasets_to_process:
                dm = [m for m in sm if m['src'] == ds]
                if not dm: continue
                print(f"  [{ds}] RMSE: {np.mean([m['feat_rmse'] for m in dm]):.6f}, "
                      f"L2: {np.mean([m['latent_l2'] for m in dm]):.4f}, "
                      f"Cos: {np.mean([m['latent_cos'] for m in dm]):.4f}")

    # Save
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved to: {output_dir}")


if __name__ == "__main__":
    main()
