"""
Visualization for Sign Language Latent Diffusion (Light-T2M based)

Based on SOKE's vis_mesh.py — uses the same feats2joints + pyrender pipeline.

Generates side-by-side comparison videos:
  [GT mesh | Generated mesh]  or  [GT skeleton | Generated skeleton]

Usage:
    # Mesh rendering (requires pyrender + SMPL-X)
    CUDA_VISIBLE_DEVICES=1 python vis_light_sign.py \
        --cfg configs/light_sign_diffusion.yaml \
        --checkpoint experiments/.../checkpoints/last.ckpt \
        --output vis_diffusion --nodebug

    # Skeleton rendering (lighter, no SMPL-X needed)
    CUDA_VISIBLE_DEVICES=1 python vis_light_sign.py \
        --cfg configs/light_sign_diffusion.yaml \
        --checkpoint experiments/.../checkpoints/last.ckpt \
        --output vis_diffusion --skeleton --nodebug

    # Custom options
    CUDA_VISIBLE_DEVICES=1 python vis_light_sign.py \
        --cfg configs/light_sign_diffusion.yaml \
        --checkpoint experiments/.../checkpoints/last.ckpt \
        --num_samples 5 --splits val --nodebug
"""

import os
import sys
import argparse
import json
import math
import numpy as np
import torch
import pytorch_lightning as pl
from tqdm import tqdm
from datetime import datetime

# ---- Parse our custom args first (before SOKE's parse_args touches sys.argv) ----
parser = argparse.ArgumentParser(description='Light-Sign Diffusion Visualization', add_help=False)
parser.add_argument('--checkpoint', type=str, required=True, help='Diffusion model checkpoint')
parser.add_argument('--output', type=str, default='vis_diffusion', help='Output directory')
parser.add_argument('--num_samples', type=int, default=5, help='Samples per dataset')
parser.add_argument('--splits', type=str, default='val', help='Comma-separated splits')
parser.add_argument('--fps', type=int, default=20, help='Video FPS')
parser.add_argument('--skeleton', action='store_true', help='Use skeleton vis (no SMPL-X needed)')
parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
parser.add_argument('--seed', type=int, default=42, help='Random seed for sampling')
custom_args, remaining = parser.parse_known_args()

os.environ['CUDA_VISIBLE_DEVICES'] = str(custom_args.gpu)

import torch
torch.backends.cudnn.enabled = False
torch.set_float32_matmul_precision('medium')

sys.argv = [sys.argv[0]] + remaining

from omegaconf import OmegaConf
from mGPT.config import parse_args
from mGPT.data.build_data import build_data
from mGPT.data.humanml.dataset_m_vq_sign import H2SMotionDatasetVQ
from mGPT.data.utils import humanml3d_collate
from torch.utils.data import DataLoader

from light_sign_diffusion import LightSignDiffusion, CachedLatentDataset, cached_collate


# =============================================================================
# Skeleton visualization (matplotlib-based, no SMPL-X dependency)
# =============================================================================

# Sign language skeleton: upper body + hands
SIGN_CONNECTIONS = [
    # Spine
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    # Left arm
    (9, 13), (13, 16), (16, 18), (18, 20),
    # Right arm
    (9, 14), (14, 17), (17, 19), (19, 21),
    # Left hand (20 = wrist)
    (20, 25), (25, 26), (26, 27),   # index
    (20, 28), (28, 29), (29, 30),   # middle
    (20, 31), (31, 32), (32, 33),   # ring
    (20, 34), (34, 35), (35, 36),   # pinky
    (20, 37), (37, 38), (38, 39),   # thumb
    # Right hand (21 = wrist)
    (21, 40), (40, 41), (41, 42),
    (21, 43), (43, 44), (44, 45),
    (21, 46), (46, 47), (47, 48),
    (21, 49), (49, 50), (50, 51),
    (21, 52), (52, 53), (53, 54),
]

BODY_COLOR = '#2196F3'
LHAND_COLOR = '#4CAF50'
RHAND_COLOR = '#FF5722'


def get_connection_color(i, j):
    if i >= 37 or j >= 37:
        return LHAND_COLOR
    if i >= 25 or j >= 25:
        return LHAND_COLOR if max(i, j) < 40 else RHAND_COLOR
    if i >= 40 or j >= 40:
        return RHAND_COLOR
    return BODY_COLOR


def render_skeleton_frame(ax, joints, title="", alpha=1.0):
    """Render a single skeleton frame on a matplotlib axis."""
    ax.clear()
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.5, 0.5)
    ax.set_zlim(-1.0, 1.0)
    ax.set_title(title, fontsize=10)
    ax.view_init(elev=10, azim=-80)
    ax.axis('off')

    n_joints = joints.shape[0]
    for (i, j) in SIGN_CONNECTIONS:
        if i < n_joints and j < n_joints:
            color = get_connection_color(i, j)
            ax.plot3D(
                [joints[i, 0], joints[j, 0]],
                [joints[i, 2], joints[j, 2]],
                [-joints[i, 1], -joints[j, 1]],
                color=color, linewidth=1.5, alpha=alpha
            )

    # Joint dots
    if n_joints > 0:
        ax.scatter3D(
            joints[:, 0], joints[:, 2], -joints[:, 1],
            c='black', s=5, alpha=alpha * 0.5
        )


def make_skeleton_video(gt_joints, gen_joints, text, save_path, fps=20):
    """Create side-by-side skeleton video: GT | Generated."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter

    T_gt = gt_joints.shape[0]
    T_gen = gen_joints.shape[0]
    T_max = max(T_gt, T_gen)

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')
    fig.suptitle(f'"{text[:80]}..."' if len(text) > 80 else f'"{text}"', fontsize=9, y=0.98)

    def update(frame):
        f_gt = min(frame, T_gt - 1)
        f_gen = min(frame, T_gen - 1)
        render_skeleton_frame(ax1, gt_joints[f_gt], title=f"GT ({T_gt}f)")
        render_skeleton_frame(ax2, gen_joints[f_gen], title=f"Generated ({T_gen}f)")

    anim = FuncAnimation(fig, update, frames=T_max, interval=1000 / fps)

    try:
        writer = FFMpegWriter(fps=fps, bitrate=2000)
        anim.save(save_path, writer=writer)
    except Exception:
        anim.save(save_path.replace('.mp4', '.gif'), writer='pillow', fps=fps)

    plt.close(fig)
    return T_max


# =============================================================================
# Mesh visualization (SOKE's vis_mesh.py approach)
# =============================================================================

def try_import_mesh_deps():
    """Try to import pyrender/trimesh/SMPLX for mesh rendering."""
    try:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import pyrender
        import trimesh
        from mGPT.utils.human_models import smpl_x, get_coord
        return pyrender, trimesh, smpl_x, get_coord
    except ImportError as e:
        print(f"[WARN] Mesh rendering deps not available: {e}")
        print("[WARN] Falling back to skeleton visualization.")
        return None, None, None, None


def feats2joints_local(features, mean, std):
    """Convert 133-dim features → SMPL-X vertices. From vis_mesh.py."""
    from mGPT.utils.human_models import get_coord
    features = features * std + mean
    zero_pose = torch.zeros(*features.shape[:-1], 36).to(features)
    shape_param = torch.tensor([[[-0.07284723, 0.1795129, -0.27608207, 0.135155, 0.10748172,
                                   0.16037364, -0.01616933, -0.03450319, 0.01369138, 0.01108842]]]).to(features)
    B, T = features.shape[:2]
    shape_param = shape_param.repeat(B, T, 1).view(B * T, -1)
    features = torch.cat([zero_pose, features], dim=-1).view(B * T, -1)
    vertices, joints = get_coord(
        root_pose=features[..., 0:3], body_pose=features[..., 3:66],
        lhand_pose=features[..., 66:111], rhand_pose=features[..., 111:156],
        jaw_pose=features[..., 156:159], shape=shape_param, expr=features[..., 159:169],
    )
    return vertices.view(B, T, -1, 3), joints.view(B, T, -1, 3)


def render_mesh_frame(img, mesh_verts, face, cam_trans):
    """Render one mesh frame. From vis_mesh.py."""
    import pyrender
    import trimesh

    mesh = trimesh.Trimesh(mesh_verts, face)
    return_mesh = mesh
    rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    mesh.apply_transform(rot)
    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0, alphaMode='OPAQUE',
        baseColorFactor=(1.0, 1.0, 0.9, 1.0)
    )
    mesh = pyrender.Mesh.from_trimesh(mesh, material=material, smooth=False)
    scene = pyrender.Scene(ambient_light=(0.3, 0.3, 0.3))
    scene.add(mesh, 'mesh')

    camera_center = [1.0 * img.shape[1] / 2, 1.0 * img.shape[0] / 2]
    camera_pose = np.eye(4)
    camera_pose[:3, 3] = cam_trans
    camera_pose[:3, :3] = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
    camera = pyrender.camera.IntrinsicsCamera(
        fx=5000, fy=5000, cx=camera_center[0], cy=camera_center[1]
    )
    scene.add(camera, pose=camera_pose)

    renderer = pyrender.OffscreenRenderer(
        viewport_width=img.shape[1], viewport_height=img.shape[0], point_size=1.0
    )
    light = pyrender.DirectionalLight(color=[1, 1, 1], intensity=5e2)
    light_pose = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
    scene.add(light, pose=light_pose)

    rgb, depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    rgb = rgb[:, :, :3].astype(np.float32)
    valid_mask = (depth > 0)[:, :, None]
    img_out = rgb * valid_mask + img * (1 - valid_mask)
    return np.array(img_out, dtype=np.uint8), return_mesh


def make_mesh_video(gt_verts, gen_verts, face, text, save_path, fps=20):
    """Side-by-side mesh video: GT | Generated."""
    from moviepy.editor import ImageSequenceClip

    h, w = 512, 512
    cam_trans = np.array([-2.6177440e-03, 0.1, -13], dtype=np.float32)

    T_gt = gt_verts.shape[0]
    T_gen = gen_verts.shape[0]
    T_max = max(T_gt, T_gen)

    frames = []
    for f in range(T_max):
        f_gt = min(f, T_gt - 1)
        f_gen = min(f, T_gen - 1)

        img_gt = np.zeros((h, w, 3), dtype=np.uint8)
        img_gt, _ = render_mesh_frame(img_gt, gt_verts[f_gt], face, cam_trans)

        img_gen = np.zeros((h, w, 3), dtype=np.uint8)
        img_gen, _ = render_mesh_frame(img_gen, gen_verts[f_gen], face, cam_trans)

        # Side by side
        combined = np.concatenate([img_gt, img_gen], axis=1)
        frames.append(combined)

    clip = ImageSequenceClip([f for f in frames], fps=fps)
    clip.write_videofile(save_path, fps=fps, logger=None)
    return T_max


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(gt_motion, gen_motion):
    """Compute per-sample metrics between GT and generated motion (both in 133-dim)."""
    T_gt = gt_motion.shape[0]
    T_gen = gen_motion.shape[0]
    T_min = min(T_gt, T_gen)

    gt = gt_motion[:T_min]
    gen = gen_motion[:T_min]

    # L1
    l1 = torch.mean(torch.abs(gt - gen)).item()

    # MSE
    mse = torch.mean((gt - gen) ** 2).item()

    # Cosine similarity (per-frame, then average)
    cos = torch.nn.functional.cosine_similarity(
        gt.reshape(T_min, -1), gen.reshape(T_min, -1), dim=-1
    ).mean().item()

    return {
        "l1": round(l1, 6),
        "mse": round(mse, 6),
        "cosine_sim": round(cos, 4),
        "len_gt": T_gt,
        "len_gen": T_gen,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    cfg = parse_args(phase="test")
    pl.seed_everything(custom_args.seed)

    output_dir = custom_args.output
    os.makedirs(output_dir, exist_ok=True)
    use_skeleton = custom_args.skeleton

    splits = [s.strip() for s in custom_args.splits.split(',')]

    print(f"\n{'=' * 70}")
    print(f"  Light-Sign Diffusion Visualization")
    print(f"{'=' * 70}")
    print(f"  Checkpoint:    {custom_args.checkpoint}")
    print(f"  Output:        {output_dir}")
    print(f"  Splits:        {splits}")
    print(f"  Num samples:   {custom_args.num_samples}")
    print(f"  Mode:          {'skeleton' if use_skeleton else 'mesh'}")
    print(f"{'=' * 70}\n")

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # ---- Load mean/std for denormalization ----
    mean = torch.load(cfg.DATASET.H2S.MEAN_PATH).to(device)
    std = torch.load(cfg.DATASET.H2S.STD_PATH).to(device)
    # Apply same filtering as SOKE's H2S.py
    mean = mean[(3 + 3 * 11):]
    mean = torch.cat([mean[:-20], mean[-10:]], dim=0)
    std = std[(3 + 3 * 11):]
    std = torch.cat([std[:-20], std[-10:]], dim=0)

    # ---- Load diffusion model ----
    print("[1/4] Loading diffusion model...")
    model = LightSignDiffusion.load_from_checkpoint(
        custom_args.checkpoint, cfg=cfg, map_location=device, strict=False,
    )
    model.eval().to(device)
    print(f"  Denoiser params: {sum(p.numel() for p in model.denoiser.parameters()):,}")

    # ---- Load AE for decoding ----
    print("[2/4] Loading AE decoder...")
    model._load_ae()
    print(f"  AE loaded: {model.ae is not None}")

    # ---- Mesh rendering deps ----
    pyrender_mod, trimesh_mod, smpl_x, get_coord_fn = None, None, None, None
    face = None
    if not use_skeleton:
        pyrender_mod, trimesh_mod, smpl_x, get_coord_fn = try_import_mesh_deps()
        if pyrender_mod is None:
            use_skeleton = True
        else:
            face = smpl_x.face

    # ---- Load data ----
    print("[3/4] Loading data...")
    cfg.TRAIN.STAGE = "vae"
    datamodule = build_data(cfg)
    hparams = datamodule.hparams

    all_metrics = []
    global_idx = 0

    for split in splits:
        print(f"\n{'=' * 60}")
        print(f"  Processing split: {split}")
        print(f"{'=' * 60}")

        # Build dataset
        base_dataset = H2SMotionDatasetVQ(
            data_root=hparams.data_root, split=split,
            mean=hparams.mean, std=hparams.std,
            max_motion_length=hparams.max_motion_length,
            min_motion_length=hparams.min_motion_length,
            win_size=hparams.get('win_size', 64),
            dataset_name=hparams.dataset_name,
            unit_length=hparams.unit_length,
            csl_root=hparams.csl_root,
            phoenix_root=hparams.get('phoenix_root', None),
        )
        print(f"  Dataset: {len(base_dataset)} samples")

        # Random subset
        np.random.seed(custom_args.seed)
        indices = np.random.choice(len(base_dataset), min(custom_args.num_samples, len(base_dataset)), replace=False)

        for idx in tqdm(indices, desc=f"Generating [{split}]"):
            try:
                text, gt_motion_tensor, m_length, name, *rest = base_dataset[int(idx)]
                src = rest[-1] if rest else "unknown"
            except Exception as e:
                print(f"  Skip idx {idx}: {e}")
                continue

            gt_motion = gt_motion_tensor.unsqueeze(0).to(device)  # (1, T, 133)
            gt_length = m_length

            # ---- Encode GT → latent (for reference) ----
            with torch.no_grad():
                gt_latent = model.ae.encode(gt_motion)  # (1, 32, 256)

            # ---- Get text embedding ----
            # We use precomputed text_hidden if available, otherwise encode on-the-fly
            # For simplicity, encode the text using mBart-like pooling from the AE encoder
            # But since we don't have mBart loaded here, use the cached approach
            # Load from precomputed cache
            cache_dir = os.path.join(cfg.DATASET.H2S.ROOT, "precomputed_latents")
            text_emb = None

            # Try to find this sample in cache by name
            import glob
            cache_pattern = os.path.join(cache_dir, split, "**", f"*{str(name).split('/')[-1]}*.npz")
            cached_files = glob.glob(cache_pattern, recursive=True)

            if cached_files:
                data = np.load(cached_files[0], allow_pickle=True)
                text_hidden = torch.from_numpy(data["text_hidden"]).float()
                text_emb = text_hidden.mean(dim=0).unsqueeze(0).to(device)  # (1, 1024)
            else:
                # Fallback: use zero embedding (unconditional generation)
                print(f"  [WARN] No cached text_emb for {name}, using zero (unconditional)")
                text_emb = torch.zeros(1, model.hparams.text_dim, device=device)

            # ---- Generate via diffusion ----
            with torch.no_grad():
                pred_latent = model.sample(text_emb)  # (1, 32, 256)
                # Decode latent → motion
                target_len = torch.tensor([gt_length], device=device)
                gen_motion = model.ae.decode(pred_latent, target_len)  # (1, T, 133)

            # ---- Metrics ----
            metrics = compute_metrics(gt_motion[0].cpu(), gen_motion[0].cpu())
            metrics["name"] = str(name)
            metrics["text"] = str(text)[:200]
            metrics["src"] = str(src)
            metrics["idx"] = int(idx)
            all_metrics.append(metrics)

            # ---- Latent comparison metrics ----
            latent_mse = torch.mean((gt_latent - pred_latent) ** 2).item()
            latent_cos = torch.nn.functional.cosine_similarity(
                gt_latent.reshape(1, -1), pred_latent.reshape(1, -1)
            ).item()
            metrics["latent_mse"] = round(latent_mse, 6)
            metrics["latent_cosine"] = round(latent_cos, 4)

            # ---- Render video ----
            safe_name = str(name).replace('/', '_').replace('\\', '_')
            video_name = f"{global_idx:04d}_{src}_{safe_name}"

            if use_skeleton:
                # Skeleton: use joints from SMPL-X or approximate from features
                gt_np = gt_motion[0].cpu()
                gen_np = gen_motion[0].cpu()

                # Try to get joints via feats2joints
                try:
                    gt_verts, gt_joints = feats2joints_local(gt_np.unsqueeze(0).to(device), mean, std)
                    gen_verts, gen_joints = feats2joints_local(gen_np.unsqueeze(0).to(device), mean, std)
                    gt_joints_np = gt_joints[0].cpu().numpy()
                    gen_joints_np = gen_joints[0].cpu().numpy()
                except Exception:
                    # Fallback: reshape features as pseudo-joints (43+45+45=133 → ~44 joints × 3)
                    gt_feat = (gt_np * std.cpu() + mean.cpu()).numpy()
                    gen_feat = (gen_np * std.cpu() + mean.cpu()).numpy()
                    n_j = gt_feat.shape[-1] // 3
                    gt_joints_np = gt_feat[:, :n_j * 3].reshape(-1, n_j, 3)
                    gen_joints_np = gen_feat[:, :n_j * 3].reshape(-1, n_j, 3)

                save_path = os.path.join(output_dir, f"{video_name}.mp4")
                make_skeleton_video(gt_joints_np, gen_joints_np, str(text), save_path, custom_args.fps)

            else:
                # Mesh rendering
                gt_np = gt_motion[0].cpu()
                gen_np = gen_motion[0].cpu()
                gt_verts, _ = feats2joints_local(gt_np.unsqueeze(0).to(device), mean, std)
                gen_verts, _ = feats2joints_local(gen_np.unsqueeze(0).to(device), mean, std)

                save_path = os.path.join(output_dir, f"{video_name}.mp4")
                make_mesh_video(
                    gt_verts[0].cpu().numpy(), gen_verts[0].cpu().numpy(),
                    face, str(text), save_path, custom_args.fps
                )

            print(f"  [{global_idx}] {src}/{safe_name}: L1={metrics['l1']:.4f}, "
                  f"cos={metrics['cosine_sim']:.3f}, lat_cos={metrics['latent_cosine']:.3f}")
            global_idx += 1

    # ---- Summary ----
    print(f"\n{'=' * 70}")
    print(f"  RESULTS SUMMARY ({len(all_metrics)} samples)")
    print(f"{'=' * 70}")

    if all_metrics:
        avg_l1 = np.mean([m['l1'] for m in all_metrics])
        avg_mse = np.mean([m['mse'] for m in all_metrics])
        avg_cos = np.mean([m['cosine_sim'] for m in all_metrics])
        avg_lat_mse = np.mean([m.get('latent_mse', 0) for m in all_metrics])
        avg_lat_cos = np.mean([m.get('latent_cosine', 0) for m in all_metrics])

        print(f"  Motion L1:         {avg_l1:.6f}")
        print(f"  Motion MSE:        {avg_mse:.6f}")
        print(f"  Motion Cosine:     {avg_cos:.4f}")
        print(f"  Latent MSE:        {avg_lat_mse:.6f}")
        print(f"  Latent Cosine:     {avg_lat_cos:.4f}")

        # Per-source breakdown
        sources = set(m['src'] for m in all_metrics)
        for src in sorted(sources):
            src_metrics = [m for m in all_metrics if m['src'] == src]
            if src_metrics:
                s_cos = np.mean([m['cosine_sim'] for m in src_metrics])
                s_l1 = np.mean([m['l1'] for m in src_metrics])
                print(f"  [{src}] L1={s_l1:.4f}, cos={s_cos:.4f} (n={len(src_metrics)})")

    # Save metrics JSON
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "checkpoint": custom_args.checkpoint,
            "num_samples": len(all_metrics),
            "averages": {
                "l1": round(float(avg_l1), 6) if all_metrics else 0,
                "mse": round(float(avg_mse), 6) if all_metrics else 0,
                "cosine_sim": round(float(avg_cos), 4) if all_metrics else 0,
                "latent_mse": round(float(avg_lat_mse), 6) if all_metrics else 0,
                "latent_cosine": round(float(avg_lat_cos), 4) if all_metrics else 0,
            },
            "samples": all_metrics,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  Metrics saved: {metrics_path}")
    print(f"  Videos saved:  {output_dir}/")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()