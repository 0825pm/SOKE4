"""
HoT-QFormer AE Reconstruction Visualization

Features:
- Supports all splits: train, val, test
- Supports all datasets: how2sign, csl, phoenix
- HoT-QFormer Autoencoder (continuous latent, no VQ-VAE)
- Multiple visualization modes: 2-panel, 3-view
- Detailed metrics with JSON export

Usage:
    # Basic usage (default: 2 samples per dataset per split)
    python vis_hot_qformer.py --cfg configs/hot_qformer_ae.yaml --checkpoint path/to/ckpt.ckpt --output vis_output --nodebug

    # Custom options
    python vis_hot_qformer.py --cfg configs/hot_qformer_ae.yaml --checkpoint path/to/ckpt.ckpt \\
        --num_samples 3 --splits val,test --datasets how2sign,csl

    # 3-view videos (front, side, top)
    python vis_hot_qformer.py --cfg configs/hot_qformer_ae.yaml --checkpoint path/to/ckpt.ckpt --three_view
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
# Skeleton Visualization Utilities — Sign Language (Upper Body + Hands Only)
# =============================================================================

def get_connections(num_joints):
    """
    Sign language skeleton connections.
    
    SMPL-X 55-joint 기준:
      Upper body: 9(spine3)→12(neck)→15(head)
                  12→13(l_collar)→16(l_shoulder)→18(l_elbow)→20(l_wrist)
                  12→14(r_collar)→17(r_shoulder)→19(r_elbow)→21(r_wrist)
      Left hand:  20→25→26→27, 20→28→29→30, 20→31→32→33, 20→34→35→36, 20→37→38→39
      Right hand: 21→40→41→42, 21→43→44→45, 21→46→47→48, 21→49→50→51, 21→52→53→54
    
    NOTE: joints 0,3,6 (pelvis, hip, knee) 제외 — SOKE upper body에서는 원점이라 선이 깨짐
    """
    upper_body = [
        (12, 15),
        (12, 13), (13, 16), (16, 18), (18, 20),
        (12, 14), (14, 17), (17, 19), (19, 21),
    ]
    
    hand_connections = []
    if num_joints >= 55:
        for finger in range(5):
            base = 25 + finger * 3
            hand_connections.extend([
                (20, base), (base, base + 1), (base + 1, base + 2)
            ])
        for finger in range(5):
            base = 40 + finger * 3
            hand_connections.extend([
                (21, base), (base, base + 1), (base + 1, base + 2)
            ])
    
    all_connections = upper_body + hand_connections
    return [(i, j) for i, j in all_connections if i < num_joints and j < num_joints]


def normalize_to_root(joints, root_idx=12):
    """Normalize joints relative to neck (joint 12)."""
    if len(joints.shape) == 3:
        root = joints[:, root_idx:root_idx+1, :]
    else:
        root = joints[root_idx:root_idx+1, :]
    return joints - root


def get_joint_colors():
    return {'body': '#2196F3', 'lhand': '#F44336', 'rhand': '#4CAF50'}


def get_valid_joint_indices(num_joints):
    """Sign language에서 유효한 joint indices (upper body + hands). Joint 9 제외."""
    upper_body_idx = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    hand_idx = list(range(25, min(55, num_joints)))
    return upper_body_idx + hand_idx


# =============================================================================
# Video Saving Functions
# =============================================================================

def save_comparison_video(gt_joints, recon_joints, save_path, title='', fps=20):
    """Save GT vs Reconstruction comparison video (2-panel, per-panel bounds)."""
    seqs = [gt_joints, recon_joints]
    panel_titles = ['Ground Truth', 'Reconstruction']
    
    T = min(seq.shape[0] for seq in seqs)
    J = gt_joints.shape[1]
    
    normalized_seqs = [normalize_to_root(seq.copy(), root_idx=12) for seq in seqs]
    
    valid_idx = get_valid_joint_indices(J)
    panel_lims = []
    for seq in normalized_seqs:
        vx = seq[:, valid_idx, 0].flatten()
        vy = seq[:, valid_idx, 1].flatten()
        mx = max(vx.max() - vx.min(), vy.max() - vy.min()) * 1.3
        if mx < 0.01:
            mx = 1.0
        cx, cy = (vx.max() + vx.min()) / 2, (vy.max() + vy.min()) / 2
        panel_lims.append(((cx - mx/2, cx + mx/2), (cy - mx/2, cy + mx/2)))
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    if title:
        fig.suptitle(title, fontsize=10)
    
    for ax, panel_title, (xlim, ylim) in zip(axes, panel_titles, panel_lims):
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
                color = colors['rhand']
                lw = 1.0
            elif i >= 25 or j >= 25:
                color = colors['lhand']
                lw = 1.0
            else:
                color = colors['body']
                lw = 1.5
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
        gif_path = save_path.replace('.mp4', '.gif')
        anim.save(gif_path, writer='pillow', fps=min(fps, 10))
    
    plt.close(fig)


def save_three_view_video(gt_joints, recon_joints, save_path, title='', fps=20):
    """Save 3-view (front, side, top) comparison video."""
    T = min(gt_joints.shape[0], recon_joints.shape[0])
    J = gt_joints.shape[1]
    
    gt_norm = normalize_to_root(gt_joints.copy(), root_idx=12)
    recon_norm = normalize_to_root(recon_joints.copy(), root_idx=12)
    
    views = [('Front', 0, 1), ('Side', 2, 1), ('Top', 0, 2)]
    valid_idx = get_valid_joint_indices(J)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    if title:
        fig.suptitle(title, fontsize=11)
    
    bounds = {}
    for view_name, xi, yi in views:
        all_data = np.concatenate([gt_norm, recon_norm], axis=0)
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
    row_titles = ['Ground Truth', 'Reconstruction']
    all_elements = []
    
    for row, (seq, row_title) in enumerate(zip([gt_norm, recon_norm], row_titles)):
        for col, (view_name, xi, yi) in enumerate(views):
            ax = axes[row, col]
            b = bounds[view_name]
            ax.set_xlim(b['xlim'])
            ax.set_ylim(b['ylim'])
            ax.set_aspect('equal')
            ax.axis('off')
            
            if row == 0:
                ax.set_title(view_name, fontsize=10, fontweight='bold')
            if col == 0:
                ax.text(-0.15, 0.5, row_title, transform=ax.transAxes,
                       fontsize=10, fontweight='bold', rotation=90, va='center')
            
            lines = []
            for (i, j) in connections:
                if i >= 40 or j >= 40:
                    color = '#4CAF50'
                elif i >= 25 or j >= 25:
                    color = '#F44336'
                else:
                    color = '#2196F3'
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
# Metrics Computation
# =============================================================================

def compute_metrics(gt_feats, recon_feats, gt_joints=None, recon_joints=None):
    """Compute reconstruction metrics."""
    metrics = {}
    
    # Feature space metrics
    metrics['feat_mse'] = float(((gt_feats - recon_feats) ** 2).mean())
    metrics['feat_rmse'] = float(np.sqrt(metrics['feat_mse']))
    metrics['feat_l1'] = float(np.abs(gt_feats - recon_feats).mean())
    
    # Part-wise feature error (SOKE 133-dim: body[:30] + lhand[30:75] + rhand[75:120] + expr[120:])
    D = gt_feats.shape[-1]
    if D == 133:
        metrics['feat_rmse_body']  = float(np.sqrt(((gt_feats[:, :30] - recon_feats[:, :30]) ** 2).mean()))
        metrics['feat_rmse_lhand'] = float(np.sqrt(((gt_feats[:, 30:75] - recon_feats[:, 30:75]) ** 2).mean()))
        metrics['feat_rmse_rhand'] = float(np.sqrt(((gt_feats[:, 75:120] - recon_feats[:, 75:120]) ** 2).mean()))
        metrics['feat_rmse_expr']  = float(np.sqrt(((gt_feats[:, 120:] - recon_feats[:, 120:]) ** 2).mean()))
    
    # Joint space metrics
    if gt_joints is not None and recon_joints is not None:
        min_len = min(len(gt_joints), len(recon_joints))
        gt_j = gt_joints[:min_len]
        recon_j = recon_joints[:min_len]
        
        diff = gt_j - recon_j
        dist = np.sqrt((diff ** 2).sum(axis=-1))  # [T, J]
        metrics['mpjpe'] = float(dist.mean())
        
        J = gt_j.shape[1]
        if J >= 55:
            body_idx = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
            metrics['mpjpe_body'] = float(dist[:, body_idx].mean())
            metrics['mpjpe_lhand'] = float(dist[:, 25:40].mean())
            metrics['mpjpe_rhand'] = float(dist[:, 40:55].mean())
        
        gt_vel = np.diff(gt_j, axis=0)
        recon_vel = np.diff(recon_j, axis=0)
        metrics['vel_error'] = float(np.abs(gt_vel - recon_vel).mean())
        
        gt_vel_mag = np.abs(gt_vel).mean()
        recon_vel_mag = np.abs(recon_vel).mean()
        metrics['vel_ratio'] = float(recon_vel_mag / (gt_vel_mag + 1e-8))
    
    return metrics


# =============================================================================
# HoT-QFormer AE Forward Function
# =============================================================================

def hot_qformer_forward(model, feats_ref, length):
    """
    Forward pass through HoT-QFormer Autoencoder.
    
    Args:
        model: HoTQFormerLitModule or HoTQFormerAutoEncoder
        feats_ref: (1, T_padded, 133) - single sample, padded
        length: int - actual length
    Returns:
        feats_pred: (1, length, 133) - reconstructed features
        ae_info: dict - latent statistics
    """
    # Get the autoencoder (handle both LitModule and raw model)
    ae = model.autoencoder if hasattr(model, 'autoencoder') else model
    
    # Encode
    motion_input = feats_ref[:, :length]  # trim to actual length
    latent = ae.encode(motion_input)  # (1, N, D)
    
    # Decode with GT length
    feats_pred = ae.decode(latent, length)  # (1, length, 133)
    
    # Collect latent statistics
    ae_info = {
        'latent': {
            'mean': float(latent.mean().item()),
            'std': float(latent.std().item()),
            'norm': float(latent.norm().item()),
            'num_queries': latent.shape[1],
            'embed_dim': latent.shape[2],
        }
    }
    
    return feats_pred, ae_info


# =============================================================================
# Dataset Source Detection
# =============================================================================

def normalize_source_name(src):
    """Normalize dataset source name."""
    src_lower = src.lower() if src else 'unknown'
    
    if 'how2sign' in src_lower or 'h2s' in src_lower:
        return 'how2sign'
    elif 'csl' in src_lower:
        return 'csl'
    elif 'phoenix' in src_lower:
        return 'phoenix'
    else:
        return src_lower


# =============================================================================
# Main Visualization Function
# =============================================================================

def main():
    # =========================
    # Parse Arguments
    # =========================
    parser = argparse.ArgumentParser(
        description='HoT-QFormer AE Reconstruction Visualization',
        add_help=False
    )
    parser.add_argument('--num_samples', type=int, default=2,
                       help='Number of samples per dataset per split (default: 2)')
    parser.add_argument('--output', type=str, default='vis_hot_qformer',
                       help='Output directory (default: vis_hot_qformer)')
    parser.add_argument('--fps', type=int, default=25,
                       help='Video FPS (default: 25)')
    parser.add_argument('--three_view', action='store_true',
                       help='Generate 3-view videos instead of 2-panel')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to HoT-QFormer AE checkpoint (.ckpt)')
    parser.add_argument('--splits', type=str, default='val,test',
                       help='Comma-separated splits to process (default: val,test)')
    parser.add_argument('--datasets', type=str, default='how2sign,csl,phoenix',
                       help='Comma-separated datasets (default: how2sign,csl,phoenix)')
    parser.add_argument('--no_video', action='store_true',
                       help='Skip video generation (metrics only)')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU device ID (default: 0)')
    
    custom_args, remaining = parser.parse_known_args()
    
    # Set CUDA device
    if custom_args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(custom_args.gpu)
    
    # Replace sys.argv for SOKE's parse_args
    sys.argv = [sys.argv[0]] + remaining
    
    # Import SOKE modules
    from mGPT.config import parse_args
    from mGPT.data.build_data import build_data
    
    # Import our modules
    from hot_qformer_ae import HoTQFormerAutoEncoder
    from lightning_module import HoTQFormerLitModule
    
    # Parse config
    cfg = parse_args(phase="test")
    
    # Force VAE stage for dataloader
    cfg.TRAIN.STAGE = "vae"
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = custom_args.output
    os.makedirs(output_dir, exist_ok=True)
    
    # Set seed
    seed = cfg.SEED_VALUE if hasattr(cfg, 'SEED_VALUE') else 42
    pl.seed_everything(seed)
    
    # Parse splits and datasets
    splits_to_process = [s.strip() for s in custom_args.splits.split(',')]
    datasets_to_process = [d.strip().lower() for d in custom_args.datasets.split(',')]
    
    # =========================
    # Print Configuration
    # =========================
    print(f"\n{'='*70}")
    print("HoT-QFormer AE Reconstruction Visualization")
    print(f"{'='*70}")
    print(f"Config: {cfg.NAME if hasattr(cfg, 'NAME') else 'Unknown'}")
    print(f"Checkpoint: {custom_args.checkpoint}")
    print(f"Output: {output_dir}")
    print(f"Samples per dataset per split: {custom_args.num_samples}")
    print(f"Splits: {splits_to_process}")
    print(f"Datasets: {datasets_to_process}")
    print(f"Video mode: {'3-view' if custom_args.three_view else '2-panel'}")
    print(f"FPS: {custom_args.fps}")
    
    # =========================
    # Build DataModule
    # =========================
    print("\n[1/3] Loading datamodule...")
    datamodule = build_data(cfg, phase="test")
    datamodule.setup(stage='test')
    
    # =========================
    # Load Model
    # =========================
    print("[2/3] Loading model...")
    
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, using CPU")
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
    print(f"  Device: {device}")
    
    # Load from Lightning checkpoint
    hot_cfg = cfg.HOT_QFORMER
    model = HoTQFormerLitModule.load_from_checkpoint(
        custom_args.checkpoint,
        cfg=cfg,
        datamodule=datamodule,
        motion_dim=hot_cfg.MOTION_DIM,
        embed_dim=hot_cfg.EMBED_DIM,
        num_queries=hot_cfg.NUM_QUERIES,
        enc_depth=hot_cfg.ENC_DEPTH,
        qformer_depth=hot_cfg.QFORMER_DEPTH,
        dec_depth=hot_cfg.DEC_DEPTH,
        num_heads=hot_cfg.ENC_NUM_HEADS,
        max_seq_len=hot_cfg.MAX_SEQ_LEN,
        map_location=device,
        weights_only=False,
    )
    model.eval()
    model.to(device)
    
    # Get feats2joints converter
    feats2joints = None
    if hasattr(datamodule, 'feats2joints'):
        feats2joints = datamodule.feats2joints
        print(f"  feats2joints: Available")
    else:
        print(f"  feats2joints: Not available (will use feature visualization)")
    
    # Print model info
    ae = model.autoencoder
    n_params = sum(p.numel() for p in ae.parameters())
    print(f"\n[Model Info]")
    print(f"  Type: HoT-QFormer Autoencoder")
    print(f"  Motion dim: {ae.motion_dim}, Embed dim: {ae.embed_dim}")
    print(f"  Bottleneck: {ae.num_queries} queries")
    print(f"  Params: {n_params:,} ({n_params/1e6:.1f}M)")
    
    # =========================
    # Process Each Split
    # =========================
    print(f"\n[3/3] Processing samples...")
    
    all_metrics = []
    global_sample_idx = 0
    
    for split in splits_to_process:
        print(f"\n{'='*70}")
        print(f"Processing {split.upper()} split")
        print(f"{'='*70}")
        
        # Get dataloader
        try:
            if split == 'train':
                datamodule.setup(stage='fit')
                dataloader = datamodule.train_dataloader()
            elif split == 'val':
                datamodule.setup(stage='fit')
                dataloader = datamodule.val_dataloader()
            else:
                datamodule.setup(stage='test')
                dataloader = datamodule.test_dataloader()
        except Exception as e:
            print(f"  Warning: Could not load {split} dataloader: {e}")
            continue
        
        # Create output subdirectory
        split_output_dir = os.path.join(output_dir, split)
        os.makedirs(split_output_dir, exist_ok=True)
        
        # Track collected samples
        collected = {ds: 0 for ds in datasets_to_process}
        target_per_dataset = custom_args.num_samples
        
        def all_collected():
            return all(collected[ds] >= target_per_dataset for ds in datasets_to_process)
        
        for batch in tqdm(dataloader, desc=f"{split}"):
            if all_collected():
                break
            
            # Move to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            feats_ref = batch['motion']
            lengths = batch['length']
            names = batch.get('name', [f'sample_{i}' for i in range(len(lengths))])
            srcs = batch.get('src', ['how2sign'] * len(lengths))
            B = feats_ref.shape[0]
            
            with torch.no_grad():
                for i in range(B):
                    if all_collected():
                        break
                    
                    length = lengths[i].item() if isinstance(lengths[i], torch.Tensor) else lengths[i]
                    if length == 0:
                        continue
                    
                    name = names[i] if names else f'sample_{global_sample_idx}'
                    src = srcs[i] if srcs else 'unknown'
                    
                    src_key = normalize_source_name(src)
                    
                    if src_key not in datasets_to_process:
                        continue
                    if collected[src_key] >= target_per_dataset:
                        continue
                    
                    # Forward through HoT-QFormer AE
                    feats_pred, ae_info = hot_qformer_forward(model, feats_ref[i:i+1], length)
                    
                    # Convert to joints
                    has_joints = False
                    gt_joints_np = None
                    recon_joints_np = None
                    
                    if feats2joints is not None:
                        try:
                            gt_input = feats_ref[i:i+1, :length].to(device)
                            recon_input = feats_pred.to(device)
                            
                            gt_result = feats2joints(gt_input)
                            recon_result = feats2joints(recon_input)
                            
                            if isinstance(gt_result, tuple):
                                gt_joints = gt_result[-1]
                                recon_joints = recon_result[-1]
                            else:
                                gt_joints = gt_result
                                recon_joints = recon_result
                            
                            gt_joints = gt_joints * POSE_SCALE
                            recon_joints = recon_joints * POSE_SCALE
                            gt_joints_np = gt_joints.cpu().numpy()
                            recon_joints_np = recon_joints.cpu().numpy()
                            
                            if gt_joints_np.ndim == 4:
                                gt_joints_np = gt_joints_np[0]
                                recon_joints_np = recon_joints_np[0]
                            
                            has_joints = True
                        except Exception as e:
                            if global_sample_idx == 0:
                                print(f"    Note: feats2joints failed ({e})")
                            has_joints = False
                    
                    # Get feature arrays
                    gt_feats_np = feats_ref[i, :length].cpu().numpy()
                    recon_feats_np = feats_pred[0].cpu().numpy()
                    
                    # Compute metrics
                    metrics = compute_metrics(gt_feats_np, recon_feats_np, gt_joints_np, recon_joints_np)
                    metrics['name'] = name
                    metrics['src'] = src_key
                    metrics['split'] = split
                    metrics['length'] = int(length)
                    metrics['ae_info'] = ae_info
                    all_metrics.append(metrics)
                    
                    # Print sample info
                    print(f"\n[{split}/{src_key}] {name}")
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
                    
                    if 'vel_ratio' in metrics:
                        print(f"  Vel ratio: {metrics['vel_ratio']:.3f}")
                    
                    # Print latent info
                    latent_info = ae_info['latent']
                    print(f"  Latent — mean: {latent_info['mean']:.4f}, "
                          f"std: {latent_info['std']:.4f}, "
                          f"norm: {latent_info['norm']:.2f}")
                    
                    # Save video
                    if has_joints and not custom_args.no_video:
                        ds_output_dir = os.path.join(split_output_dir, src_key)
                        os.makedirs(ds_output_dir, exist_ok=True)
                        
                        safe_name = name.replace('/', '_').replace('\\', '_')
                        
                        if custom_args.three_view:
                            video_path = os.path.join(ds_output_dir, 
                                                      f'{collected[src_key]:03d}_{safe_name}_3view.mp4')
                            save_three_view_video(gt_joints_np, recon_joints_np, video_path,
                                                 f'{split}/{src_key}: {name}', custom_args.fps)
                        else:
                            video_path = os.path.join(ds_output_dir, 
                                                      f'{collected[src_key]:03d}_{safe_name}.mp4')
                            save_comparison_video(gt_joints_np, recon_joints_np, video_path,
                                                 f'{split}/{src_key}: {name}', custom_args.fps)
                        print(f"  Saved: {video_path}")
                    
                    collected[src_key] += 1
                    global_sample_idx += 1
        
        # Print collection summary
        print(f"\n[{split}] Collection summary:")
        for ds, count in collected.items():
            print(f"  {ds}: {count}/{target_per_dataset}")
    
    # =========================
    # Print Summary
    # =========================
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    print(f"Total samples: {len(all_metrics)}")
    
    if all_metrics:
        print(f"\n[Overall]")
        print(f"  Avg Feature RMSE: {np.mean([m['feat_rmse'] for m in all_metrics]):.6f}")
        if 'mpjpe' in all_metrics[0]:
            print(f"  Avg MPJPE: {np.mean([m['mpjpe'] for m in all_metrics]):.4f}")
        
        # Per-split metrics
        for split in splits_to_process:
            split_metrics = [m for m in all_metrics if m.get('split') == split]
            if not split_metrics:
                continue
            
            print(f"\n[{split.upper()}] ({len(split_metrics)} samples)")
            print(f"  Avg Feature RMSE: {np.mean([m['feat_rmse'] for m in split_metrics]):.6f}")
            if 'mpjpe' in split_metrics[0]:
                print(f"  Avg MPJPE: {np.mean([m['mpjpe'] for m in split_metrics]):.4f}")
            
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
        
        # Latent stats
        print(f"\n[Latent Statistics]")
        latent_means = [m['ae_info']['latent']['mean'] for m in all_metrics]
        latent_stds = [m['ae_info']['latent']['std'] for m in all_metrics]
        latent_norms = [m['ae_info']['latent']['norm'] for m in all_metrics]
        print(f"  Avg latent mean: {np.mean(latent_means):.4f} ± {np.std(latent_means):.4f}")
        print(f"  Avg latent std:  {np.mean(latent_stds):.4f} ± {np.std(latent_stds):.4f}")
        print(f"  Avg latent norm: {np.mean(latent_norms):.2f} ± {np.std(latent_norms):.2f}")
    
    # =========================
    # Save Metrics to JSON
    # =========================
    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")
    
    # Save config summary
    config_summary = {
        'config_name': cfg.NAME if hasattr(cfg, 'NAME') else 'Unknown',
        'timestamp': timestamp,
        'checkpoint': custom_args.checkpoint,
        'num_samples_per_dataset_per_split': custom_args.num_samples,
        'splits': splits_to_process,
        'datasets': datasets_to_process,
        'model_type': 'HoT-QFormer Autoencoder',
        'nfeats': hot_cfg.MOTION_DIM,
        'num_queries': hot_cfg.NUM_QUERIES,
        'embed_dim': hot_cfg.EMBED_DIM,
        'total_samples': len(all_metrics),
    }
    config_path = os.path.join(output_dir, 'config_summary.json')
    with open(config_path, 'w') as f:
        json.dump(config_summary, f, indent=2)
    
    print(f"Config summary saved to: {config_path}")
    print(f"\nOutput directory: {output_dir}")


if __name__ == "__main__":
    main()