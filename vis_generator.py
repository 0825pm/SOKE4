"""
Text-to-Sign Generator Visualization

Shows GT motion vs Generated motion from text input.

Usage:
    python vis_generator.py --cfg configs/generator.yaml \
        --checkpoint path/to/generator.ckpt --output vis_generator --nodebug

    python vis_generator.py --cfg configs/generator.yaml \
        --checkpoint path/to/generator.ckpt --num_samples 3 --splits val --three_view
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
# Constants
# =============================================================================
POSE_SCALE = 2.0


# =============================================================================
# Skeleton Visualization Utilities (same as vis_hot_qformer.py)
# =============================================================================

def get_connections(num_joints):
    upper_body = [
        (12, 15),
        (12, 13), (13, 16), (16, 18), (18, 20),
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
    all_connections = upper_body + hand_connections
    return [(i, j) for i, j in all_connections if i < num_joints and j < num_joints]


def normalize_to_root(joints, root_idx=12):
    if len(joints.shape) == 3:
        root = joints[:, root_idx:root_idx+1, :]
    else:
        root = joints[root_idx:root_idx+1, :]
    return joints - root


def get_joint_colors():
    return {'body': '#2196F3', 'lhand': '#F44336', 'rhand': '#4CAF50'}


def get_valid_joint_indices(num_joints):
    upper_body_idx = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    hand_idx = list(range(25, min(55, num_joints)))
    return upper_body_idx + hand_idx


# =============================================================================
# Video Saving (adapted: adds text caption display)
# =============================================================================

def save_comparison_video(gt_joints, gen_joints, save_path, title='', text_caption='', fps=20):
    """Save GT vs Generated comparison video with text caption."""
    seqs = [gt_joints, gen_joints]
    panel_titles = ['Ground Truth', 'Generated']
    
    T = min(seq.shape[0] for seq in seqs)
    J = gt_joints.shape[1]
    
    normalized_seqs = [normalize_to_root(seq.copy(), root_idx=12) for seq in seqs]
    
    # Shared bounds — GT and Generated use the same scale
    valid_idx = get_valid_joint_indices(J)
    all_vx = np.concatenate([seq[:, valid_idx, 0].flatten() for seq in normalized_seqs])
    all_vy = np.concatenate([seq[:, valid_idx, 1].flatten() for seq in normalized_seqs])
    mx = max(all_vx.max() - all_vx.min(), all_vy.max() - all_vy.min()) * 1.3
    if mx < 0.01:
        mx = 1.0
    cx, cy = (all_vx.max() + all_vx.min()) / 2, (all_vy.max() + all_vy.min()) / 2
    shared_lim = ((cx - mx/2, cx + mx/2), (cy - mx/2, cy + mx/2))
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    
    # Title with text caption
    if text_caption:
        wrapped = text_caption[:120] + ('...' if len(text_caption) > 120 else '')
        fig.suptitle(f'{title}\n"{wrapped}"', fontsize=9, style='italic')
    elif title:
        fig.suptitle(title, fontsize=10)
    
    for ax, panel_title in zip(axes, panel_titles):
        xlim, ylim = shared_lim
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(panel_title, fontsize=11, fontweight='bold')
    
    connections = get_connections(J)
    colors = get_joint_colors()
    all_lines = []
    all_scatters = []
    upper_body_idx = [i for i in [12, 13, 14, 15, 16, 17, 18, 19, 20, 21] if i < J]
    
    for ax in axes:
        lines = []
        for (i, j) in connections:
            if i >= 40 or j >= 40:
                color = colors['rhand']; lw = 1.0
            elif i >= 25 or j >= 25:
                color = colors['lhand']; lw = 1.0
            else:
                color = colors['body']; lw = 1.5
            line, = ax.plot([], [], color=color, linewidth=lw, alpha=0.8)
            lines.append((line, i, j))
        all_lines.append(lines)
        body_scatter = ax.scatter([], [], c=colors['body'], s=10, zorder=5)
        lhand_scatter = ax.scatter([], [], c=colors['lhand'], s=5, zorder=5)
        rhand_scatter = ax.scatter([], [], c=colors['rhand'], s=5, zorder=5)
        all_scatters.append((body_scatter, lhand_scatter, rhand_scatter))
    
    plt.tight_layout()
    
    def update(frame):
        for panel_idx, (seq, lines, scatters) in enumerate(zip(normalized_seqs, all_lines, all_scatters)):
            frame_data = seq[min(frame, len(seq)-1)]
            x, y = frame_data[:, 0], frame_data[:, 1]
            for (line, i, j) in lines:
                line.set_data([x[i], x[j]], [y[i], y[j]])
            body_scatter, lhand_scatter, rhand_scatter = scatters
            body_scatter.set_offsets(np.c_[x[upper_body_idx], y[upper_body_idx]])
            if J > 25:
                lhand_scatter.set_offsets(np.c_[x[25:40], y[25:40]])
            if J > 40:
                rhand_scatter.set_offsets(np.c_[x[40:55], y[40:55]])
        return []
    
    anim = FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=False)
    try:
        writer = FFMpegWriter(fps=fps, bitrate=2000)
        anim.save(save_path, writer=writer)
    except Exception as e:
        print(f"    FFMpeg error: {e}, trying GIF...")
        anim.save(save_path.replace('.mp4', '.gif'), writer='pillow', fps=min(fps, 10))
    plt.close(fig)


def save_three_view_video(gt_joints, gen_joints, save_path, title='', text_caption='', fps=20):
    """Save 3-view comparison with text caption."""
    T = min(gt_joints.shape[0], gen_joints.shape[0])
    J = gt_joints.shape[1]
    gt_norm = normalize_to_root(gt_joints.copy(), root_idx=12)
    gen_norm = normalize_to_root(gen_joints.copy(), root_idx=12)
    
    views = [('Front', 0, 1), ('Side', 2, 1), ('Top', 0, 2)]
    valid_idx = get_valid_joint_indices(J)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    if text_caption:
        wrapped = text_caption[:120] + ('...' if len(text_caption) > 120 else '')
        fig.suptitle(f'{title}\n"{wrapped}"', fontsize=9, style='italic')
    elif title:
        fig.suptitle(title, fontsize=11)
    
    bounds = {}
    for view_name, xi, yi in views:
        all_data = np.concatenate([gt_norm, gen_norm], axis=0)
        all_x = all_data[:, valid_idx, xi].flatten()
        all_y = all_data[:, valid_idx, yi].flatten()
        max_range = max(all_x.max() - all_x.min(), all_y.max() - all_y.min()) * 1.2
        x_mid = (all_x.max() + all_x.min()) / 2
        y_mid = (all_y.max() + all_y.min()) / 2
        bounds[view_name] = {
            'xlim': (x_mid - max_range/2, x_mid + max_range/2),
            'ylim': (y_mid - max_range/2, y_mid + max_range/2),
        }
    
    connections = get_connections(J)
    row_titles = ['Ground Truth', 'Generated']
    all_elements = []
    
    for row, (seq, row_title) in enumerate(zip([gt_norm, gen_norm], row_titles)):
        for col, (view_name, xi, yi) in enumerate(views):
            ax = axes[row, col]
            b = bounds[view_name]
            ax.set_xlim(b['xlim']); ax.set_ylim(b['ylim'])
            ax.set_aspect('equal'); ax.axis('off')
            if row == 0:
                ax.set_title(view_name, fontsize=10, fontweight='bold')
            if col == 0:
                ax.text(-0.15, 0.5, row_title, transform=ax.transAxes,
                       fontsize=10, fontweight='bold', rotation=90, va='center')
            lines = []
            for (i, j) in connections:
                color = '#4CAF50' if (i >= 40 or j >= 40) else ('#F44336' if (i >= 25 or j >= 25) else '#2196F3')
                line, = ax.plot([], [], color=color, linewidth=1.2, alpha=0.8)
                lines.append((line, i, j))
            scatter = ax.scatter([], [], c='black', s=5, zorder=5)
            all_elements.append((seq, lines, scatter, xi, yi))
    
    plt.tight_layout()
    
    def update(frame):
        for (seq, lines, scatter, xi, yi) in all_elements:
            frame_data = seq[min(frame, len(seq)-1)]
            x, y = frame_data[:, xi], frame_data[:, yi]
            for (line, i, j) in lines:
                line.set_data([x[i], x[j]], [y[i], y[j]])
            valid = get_valid_joint_indices(frame_data.shape[0])
            scatter.set_offsets(np.c_[x[valid], y[valid]])
        return []
    
    anim = FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=False)
    try:
        writer = FFMpegWriter(fps=fps, bitrate=3000)
        anim.save(save_path, writer=writer)
    except Exception:
        anim.save(save_path.replace('.mp4', '.gif'), writer='pillow', fps=min(fps, 10))
    plt.close(fig)


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(gt_feats, gen_feats, gt_joints=None, gen_joints=None):
    """Compute generation metrics (GT vs Generated)."""
    metrics = {}
    
    metrics['feat_mse'] = float(((gt_feats - gen_feats) ** 2).mean())
    metrics['feat_rmse'] = float(np.sqrt(metrics['feat_mse']))
    metrics['feat_l1'] = float(np.abs(gt_feats - gen_feats).mean())
    
    D = gt_feats.shape[-1]
    if D == 133:
        metrics['feat_rmse_body']  = float(np.sqrt(((gt_feats[:, :30] - gen_feats[:, :30]) ** 2).mean()))
        metrics['feat_rmse_lhand'] = float(np.sqrt(((gt_feats[:, 30:75] - gen_feats[:, 30:75]) ** 2).mean()))
        metrics['feat_rmse_rhand'] = float(np.sqrt(((gt_feats[:, 75:120] - gen_feats[:, 75:120]) ** 2).mean()))
        metrics['feat_rmse_expr']  = float(np.sqrt(((gt_feats[:, 120:] - gen_feats[:, 120:]) ** 2).mean()))
    
    if gt_joints is not None and gen_joints is not None:
        min_len = min(len(gt_joints), len(gen_joints))
        gt_j = gt_joints[:min_len]
        gen_j = gen_joints[:min_len]
        dist = np.sqrt(((gt_j - gen_j) ** 2).sum(axis=-1))
        metrics['mpjpe'] = float(dist.mean())
        J = gt_j.shape[1]
        if J >= 55:
            body_idx = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
            metrics['mpjpe_body'] = float(dist[:, body_idx].mean())
            metrics['mpjpe_lhand'] = float(dist[:, 25:40].mean())
            metrics['mpjpe_rhand'] = float(dist[:, 40:55].mean())
        gt_vel = np.diff(gt_j, axis=0)
        gen_vel = np.diff(gen_j, axis=0)
        metrics['vel_error'] = float(np.abs(gt_vel - gen_vel).mean())
        metrics['vel_ratio'] = float(np.abs(gen_vel).mean() / (np.abs(gt_vel).mean() + 1e-8))
    
    return metrics


# =============================================================================
# Dataset Source Detection
# =============================================================================

def normalize_source_name(src):
    src_lower = src.lower() if src else 'unknown'
    if 'how2sign' in src_lower or 'h2s' in src_lower:
        return 'how2sign'
    elif 'csl' in src_lower:
        return 'csl'
    elif 'phoenix' in src_lower:
        return 'phoenix'
    return src_lower


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Text-to-Sign Generator Visualization',
        add_help=False
    )
    parser.add_argument('--num_samples', type=int, default=2)
    parser.add_argument('--output', type=str, default='vis_generator')
    parser.add_argument('--fps', type=int, default=25)
    parser.add_argument('--three_view', action='store_true')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to generator checkpoint (.ckpt)')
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
    from sign_language_generator import SignLanguageGeneratorLit, TextMotionDataset
    from mGPT.data.humanml.dataset_t2m_token import Text2MotionDatasetToken
    from mGPT.data.utils import humanml3d_collate
    from torch.utils.data import DataLoader
    
    cfg = parse_args(phase="test")
    cfg.TRAIN.STAGE = "vae"
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = custom_args.output
    os.makedirs(output_dir, exist_ok=True)
    
    seed = cfg.SEED_VALUE if hasattr(cfg, 'SEED_VALUE') else 42
    pl.seed_everything(seed)
    
    splits_to_process = [s.strip() for s in custom_args.splits.split(',')]
    datasets_to_process = [d.strip().lower() for d in custom_args.datasets.split(',')]
    
    print(f"\n{'='*70}")
    print("Text-to-Sign Generator Visualization")
    print(f"{'='*70}")
    print(f"Checkpoint: {custom_args.checkpoint}")
    print(f"Output: {output_dir}")
    print(f"Samples per dataset per split: {custom_args.num_samples}")
    print(f"Splits: {splits_to_process}")
    print(f"Datasets: {datasets_to_process}")
    
    # ---- DataModule (for feats2joints) ----
    print("\n[1/3] Loading datamodule...")
    datamodule = build_data(cfg, phase="test")
    
    feats2joints = None
    if hasattr(datamodule, 'feats2joints'):
        feats2joints = datamodule.feats2joints
        print(f"  feats2joints: Available")
    
    # ---- Model ----
    print("[2/3] Loading model...")
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    
    model = SignLanguageGeneratorLit.load_from_checkpoint(
        custom_args.checkpoint,
        cfg=cfg,
        datamodule=datamodule,
        map_location=device,
        weights_only=False,
    )
    model.eval()
    model.to(device)
    
    gen = model.model
    n_trainable = sum(p.numel() for p in gen.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in gen.parameters())
    print(f"\n[Model Info]")
    print(f"  Type: SignLanguageGenerator")
    print(f"  Bottleneck: {gen.ae_num_queries} queries x {gen.ae_embed_dim} dim")
    print(f"  Params: {n_total:,} total, {n_trainable:,} trainable")
    print(f"  Phase: {'A (AE frozen)' if gen.freeze_ae else 'B (AE decoder trainable)'}")
    
    # ---- Process each split ----
    print(f"\n[3/3] Processing samples...")
    
    all_metrics = []
    global_sample_idx = 0
    
    for split in splits_to_process:
        print(f"\n{'='*70}")
        print(f"Processing {split.upper()} split")
        print(f"{'='*70}")
        
        # Build TextMotionDataset for this split
        hparams = datamodule.hparams
        try:
            base_ds = Text2MotionDatasetToken(
                data_root=hparams.data_root, split=split,
                mean=hparams.mean, std=hparams.std,
                max_motion_length=hparams.max_motion_length,
                min_motion_length=hparams.min_motion_length,
                dataset_name=hparams.dataset_name,
                unit_length=hparams.unit_length,
                csl_root=hparams.csl_root,
                phoenix_root=hparams.get('phoenix_root', None),
            )
            dataset = TextMotionDataset(base_ds)
            dataloader = DataLoader(
                dataset, batch_size=1, shuffle=False,
                num_workers=4, collate_fn=humanml3d_collate,
            )
        except Exception as e:
            print(f"  Warning: Could not load {split}: {e}")
            continue
        
        split_output_dir = os.path.join(output_dir, split)
        os.makedirs(split_output_dir, exist_ok=True)
        
        collected = {ds: 0 for ds in datasets_to_process}
        target_per_dataset = custom_args.num_samples
        
        def all_collected():
            return all(collected[ds] >= target_per_dataset for ds in datasets_to_process)
        
        for batch in tqdm(dataloader, desc=f"{split}"):
            if all_collected():
                break
            
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            
            texts = batch.get('text', [None])
            motion_gt = batch['motion']
            lengths = batch['length']
            srcs = batch.get('src', ['how2sign'])
            B = motion_gt.shape[0]
            
            with torch.no_grad():
                for i in range(B):
                    if all_collected():
                        break
                    
                    length = lengths[i].item() if isinstance(lengths[i], torch.Tensor) else lengths[i]
                    if length == 0 or texts[i] is None:
                        continue
                    
                    text = texts[i]
                    src = srcs[i] if srcs else 'unknown'
                    src_key = normalize_source_name(src)
                    
                    if src_key not in datasets_to_process:
                        continue
                    if collected[src_key] >= target_per_dataset:
                        continue
                    
                    # ---- Generate motion from text ----
                    gen_motions, pred_latent = gen.generate(
                        texts=[text],
                        target_lengths=[length],  # GT length for fair comparison
                        src=[src],
                    )
                    gen_motion = gen_motions[0]  # (T, 133)
                    
                    # Also get GT latent for comparison
                    gt_latent = gen.encode_motion(motion_gt[i:i+1, :length])
                    
                    # ---- Convert to joints ----
                    has_joints = False
                    gt_joints_np = gen_joints_np = None
                    
                    if feats2joints is not None:
                        try:
                            gt_input = motion_gt[i:i+1, :length].to(device)
                            gen_input = gen_motion.unsqueeze(0).to(device)
                            
                            gt_result = feats2joints(gt_input)
                            gen_result = feats2joints(gen_input)
                            
                            if isinstance(gt_result, tuple):
                                gt_joints = gt_result[-1]
                                gen_joints = gen_result[-1]
                            else:
                                gt_joints = gt_result
                                gen_joints = gen_result
                            
                            gt_joints_np = (gt_joints * POSE_SCALE).cpu().numpy()
                            gen_joints_np = (gen_joints * POSE_SCALE).cpu().numpy()
                            
                            if gt_joints_np.ndim == 4:
                                gt_joints_np = gt_joints_np[0]
                                gen_joints_np = gen_joints_np[0]
                            
                            has_joints = True
                        except Exception as e:
                            if global_sample_idx == 0:
                                print(f"    Note: feats2joints failed ({e})")
                    
                    # ---- Metrics ----
                    gt_feats_np = motion_gt[i, :length].cpu().numpy()
                    gen_feats_np = gen_motion.cpu().numpy()
                    
                    metrics = compute_metrics(gt_feats_np, gen_feats_np, gt_joints_np, gen_joints_np)
                    
                    # Latent distance
                    latent_dist = float((pred_latent[0] - gt_latent[0]).norm().item())
                    metrics['latent_l2'] = latent_dist
                    metrics['latent_cos'] = float(
                        torch.nn.functional.cosine_similarity(
                            pred_latent[0].flatten().unsqueeze(0),
                            gt_latent[0].flatten().unsqueeze(0)
                        ).item()
                    )
                    
                    metrics['text'] = text
                    metrics['src'] = src_key
                    metrics['split'] = split
                    metrics['length'] = int(length)
                    all_metrics.append(metrics)
                    
                    # ---- Print ----
                    print(f"\n[{split}/{src_key}] {text[:80]}{'...' if len(text) > 80 else ''}")
                    print(f"  Length: {length} frames")
                    print(f"  Feature RMSE: {metrics['feat_rmse']:.6f}")
                    if 'feat_rmse_body' in metrics:
                        print(f"  Feature RMSE — Body: {metrics['feat_rmse_body']:.6f}, "
                              f"LHand: {metrics['feat_rmse_lhand']:.6f}, "
                              f"RHand: {metrics['feat_rmse_rhand']:.6f}")
                    if has_joints and 'mpjpe' in metrics:
                        print(f"  MPJPE: {metrics['mpjpe']:.4f}")
                        if 'mpjpe_body' in metrics:
                            print(f"  MPJPE — Body: {metrics['mpjpe_body']:.4f}, "
                                  f"LHand: {metrics['mpjpe_lhand']:.4f}, "
                                  f"RHand: {metrics['mpjpe_rhand']:.4f}")
                    print(f"  Latent L2: {latent_dist:.4f}, Cosine: {metrics['latent_cos']:.4f}")
                    if 'vel_ratio' in metrics:
                        print(f"  Vel ratio: {metrics['vel_ratio']:.3f}")
                    
                    # ---- Save video ----
                    if has_joints and not custom_args.no_video:
                        ds_output_dir = os.path.join(split_output_dir, src_key)
                        os.makedirs(ds_output_dir, exist_ok=True)
                        safe_text = text[:40].replace('/', '_').replace('\\', '_').replace(' ', '_')
                        
                        if custom_args.three_view:
                            video_path = os.path.join(ds_output_dir,
                                                      f'{collected[src_key]:03d}_{safe_text}_3view.mp4')
                            save_three_view_video(gt_joints_np, gen_joints_np, video_path,
                                                 f'{split}/{src_key}', text, custom_args.fps)
                        else:
                            video_path = os.path.join(ds_output_dir,
                                                      f'{collected[src_key]:03d}_{safe_text}.mp4')
                            save_comparison_video(gt_joints_np, gen_joints_np, video_path,
                                                 f'{split}/{src_key}', text, custom_args.fps)
                        print(f"  Saved: {video_path}")
                    
                    collected[src_key] += 1
                    global_sample_idx += 1
        
        print(f"\n[{split}] Collection summary:")
        for ds, count in collected.items():
            print(f"  {ds}: {count}/{target_per_dataset}")
    
    # ---- Summary ----
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    print(f"Total samples: {len(all_metrics)}")
    
    if all_metrics:
        print(f"\n[Overall]")
        print(f"  Avg Feature RMSE: {np.mean([m['feat_rmse'] for m in all_metrics]):.6f}")
        print(f"  Avg Latent L2:    {np.mean([m['latent_l2'] for m in all_metrics]):.4f}")
        print(f"  Avg Latent Cos:   {np.mean([m['latent_cos'] for m in all_metrics]):.4f}")
        if 'mpjpe' in all_metrics[0]:
            print(f"  Avg MPJPE:        {np.mean([m['mpjpe'] for m in all_metrics]):.4f}")
        
        for split in splits_to_process:
            split_metrics = [m for m in all_metrics if m.get('split') == split]
            if not split_metrics:
                continue
            print(f"\n[{split.upper()}] ({len(split_metrics)} samples)")
            print(f"  Feature RMSE: {np.mean([m['feat_rmse'] for m in split_metrics]):.6f}")
            print(f"  Latent L2:    {np.mean([m['latent_l2'] for m in split_metrics]):.4f}")
            print(f"  Latent Cos:   {np.mean([m['latent_cos'] for m in split_metrics]):.4f}")
            
            for ds in datasets_to_process:
                ds_metrics = [m for m in split_metrics if m.get('src') == ds]
                if not ds_metrics:
                    continue
                print(f"\n    [{ds}] ({len(ds_metrics)} samples)")
                print(f"      Feature RMSE: {np.mean([m['feat_rmse'] for m in ds_metrics]):.6f}")
                if 'mpjpe' in ds_metrics[0]:
                    print(f"      MPJPE: {np.mean([m['mpjpe'] for m in ds_metrics]):.4f}")
                    if 'mpjpe_body' in ds_metrics[0]:
                        print(f"      MPJPE — Body: {np.mean([m['mpjpe_body'] for m in ds_metrics]):.4f}, "
                              f"LHand: {np.mean([m['mpjpe_lhand'] for m in ds_metrics]):.4f}, "
                              f"RHand: {np.mean([m['mpjpe_rhand'] for m in ds_metrics]):.4f}")
    
    # ---- Save ----
    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")
    
    config_summary = {
        'config_name': cfg.NAME if hasattr(cfg, 'NAME') else 'Unknown',
        'timestamp': timestamp,
        'checkpoint': custom_args.checkpoint,
        'num_samples_per_dataset_per_split': custom_args.num_samples,
        'splits': splits_to_process,
        'datasets': datasets_to_process,
        'model_type': 'SignLanguageGenerator',
        'phase': 'A (AE frozen)' if gen.freeze_ae else 'B (AE decoder trainable)',
        'total_samples': len(all_metrics),
    }
    config_path = os.path.join(output_dir, 'config_summary.json')
    with open(config_path, 'w') as f:
        json.dump(config_summary, f, indent=2)
    
    print(f"Config summary saved to: {config_path}")
    print(f"\nOutput directory: {output_dir}")


if __name__ == "__main__":
    main()