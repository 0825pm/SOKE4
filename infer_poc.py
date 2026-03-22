"""
infer_poc.py — Inference & quick evaluation for Text2Sign POC

Usage:
    python infer_poc.py \
        --checkpoint experiments/poc_v1/checkpoints/best.pt \
        --mean_path /path/to/mean.pt \
        --std_path /path/to/std.pt \
        --texts "a person signs hello" "一个人在打手语"
"""

import argparse
import numpy as np
import torch
from models.poc.poc_model import Text2SignPOC


def denormalize(poses, mean, std):
    """Inverse normalize: pose * std + mean."""
    return poses * (std + 1e-10) + mean


def compute_per_part_stats(poses, pose_dim=133):
    """Compute per-part statistics for generated poses."""
    if pose_dim == 133:
        parts = {
            "neck":       (0, 3),
            "upper_body": (3, 30),
            "left_hand":  (30, 75),
            "right_hand": (75, 120),
            "jaw":        (120, 123),
            "expression": (123, 133),
        }
    elif pose_dim == 120:
        parts = {
            "neck":       (0, 3),
            "upper_body": (3, 30),
            "left_hand":  (30, 75),
            "right_hand": (75, 120),
        }
    else:
        parts = {"all": (0, pose_dim)}

    stats = {}
    for name, (s, e) in parts.items():
        part_data = poses[:, s:e]
        stats[name] = {
            "mean": float(part_data.mean()),
            "std": float(part_data.std()),
            "min": float(part_data.min()),
            "max": float(part_data.max()),
        }
    return stats


def compute_velocity_smoothness(poses):
    """Compute velocity and acceleration statistics for smoothness check."""
    vel = np.diff(poses, axis=0)       # [T-1, D]
    acc = np.diff(vel, axis=0)         # [T-2, D]
    return {
        "vel_mean": float(np.abs(vel).mean()),
        "vel_std": float(vel.std()),
        "acc_mean": float(np.abs(acc).mean()),
        "acc_std": float(acc.std()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mean_path", type=str, required=True)
    parser.add_argument("--std_path", type=str, required=True)
    parser.add_argument("--texts", type=str, nargs="+", default=[
        "a person waves hello",
        "我今天去学校",
        "the weather is very nice today",
    ])
    parser.add_argument("--output_dir", type=str, default="outputs/poc_infer")
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()

    import os
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model_args = ckpt.get("args", {})

    model = Text2SignPOC(
        mt5_name=model_args.get("mt5_name", "google/mt5-base"),
        t_max=model_args.get("t_max", 400),
        pose_dim=model_args.get("pose_dim", 133),
        lora_r=model_args.get("lora_r", 16),
        lora_alpha=model_args.get("lora_alpha", 32),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    # Load mean/std
    mean = torch.load(args.mean_path, map_location="cpu").numpy()
    std = torch.load(args.std_path, map_location="cpu").numpy()
    pose_dim = model_args.get("pose_dim", 133)
    if mean.shape[-1] > pose_dim:
        mean = mean[..., :pose_dim]
        std = std[..., :pose_dim]

    # Generate
    print(f"\nGenerating poses for {len(args.texts)} texts...")
    results = model.generate(args.texts, device=device)

    for i, (text, poses) in enumerate(zip(args.texts, results)):
        # Denormalize
        poses_raw = denormalize(poses, mean, std)

        print(f"\n{'='*60}")
        print(f"[{i}] \"{text}\"")
        print(f"     Generated: {poses_raw.shape[0]} frames, {poses_raw.shape[1]}D")

        # Per-part stats
        stats = compute_per_part_stats(poses_raw, pose_dim)
        for part, s in stats.items():
            print(f"     {part:12s}: mean={s['mean']:+.3f}  std={s['std']:.3f}  "
                  f"range=[{s['min']:+.3f}, {s['max']:+.3f}]")

        # Velocity smoothness
        smooth = compute_velocity_smoothness(poses_raw)
        print(f"     velocity:    mean={smooth['vel_mean']:.4f}  std={smooth['vel_std']:.4f}")
        print(f"     accel:       mean={smooth['acc_mean']:.4f}  std={smooth['acc_std']:.4f}")

        # Save
        save_path = os.path.join(args.output_dir, f"sample_{i:03d}.npy")
        np.save(save_path, poses_raw)
        print(f"     Saved → {save_path}")

    print(f"\n✅ Done. Results in {args.output_dir}")


if __name__ == "__main__":
    main()
