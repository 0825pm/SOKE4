"""
train_poc.py — Text2Sign POC Training (using SOKE dataloader + FK eval)

Usage:
    python train_poc.py \
        --data_root ./data/How2Sign \
        --csl_root ./data/CSL-Daily \
        --phoenix_root ./data/Phoenix_2014T \
        --mean_path ./data/CSL-Daily/mean.pt \
        --std_path ./data/CSL-Daily/std.pt \
        --output_dir experiments/poc_v2
"""

import os
import sys
import math
import time
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

# ──── SOKE imports ────
from mGPT.data.humanml.dataset_t2m import Text2MotionDataset
from mGPT.utils.human_models import get_coord, rigid_align
from models.poc.poc_model import Text2SignPOC, Text2SignLoss


# ──────────────────────────────────────────────────────────
# FK: 133D normalized → SMPLX joints (from SOKE H2S.py)
# ──────────────────────────────────────────────────────────
SHAPE_PARAM = torch.tensor([[-0.07284723, 0.1795129, -0.27608207, 0.135155, 0.10748172,
                              0.16037364, -0.01616933, -0.03450319, 0.01369138, 0.01108842]])


@torch.no_grad()
def feats2joints(features, mean, std):
    """
    133D normalized features → SMPLX joints [N, J, 3]
    Follows exactly SOKE's H2S.feats2joints / vis_mesh.feats2joints pattern.
    """
    # Denormalize
    features = features * std + mean

    B, T = features.shape[:2]
    # Pad zeros for root_orient(3) + lower_body(33) = 36D
    zero_pose = torch.zeros(B, T, 36, device=features.device, dtype=features.dtype)
    shape_param = SHAPE_PARAM.to(features.device).expand(B, T, -1).reshape(B * T, -1)

    features = torch.cat([zero_pose, features], dim=-1).view(B * T, -1)  # 133+36=169
    vertices, joints = get_coord(
        root_pose=features[..., 0:3],
        body_pose=features[..., 3:66],
        lhand_pose=features[..., 66:111],
        rhand_pose=features[..., 111:156],
        jaw_pose=features[..., 156:159],
        shape=shape_param,
        expr=features[..., 159:169],
    )
    # joints: [B*T, num_joints, 3]
    return joints.reshape(B, T, -1, 3), vertices.reshape(B, T, -1, 3)


# ──────────────────────────────────────────────────────────
# MPJPE / PA-MPJPE computation (from SOKE metrics/utils.py)
# ──────────────────────────────────────────────────────────
def compute_mpjpe_batch(pred_joints, gt_joints, lengths):
    """
    pred_joints: [B, T, J, 3]
    gt_joints:   [B, T, J, 3]
    lengths:     [B]
    Returns: dict with per-part MPJPE (mm)
    """
    mpjpe_all = []
    pa_mpjpe_all = []

    pred_np = pred_joints.detach().cpu().numpy()
    gt_np = gt_joints.detach().cpu().numpy()

    for i in range(len(lengths)):
        T = lengths[i]
        p = pred_np[i, :T]   # [T, J, 3]
        g = gt_np[i, :T]     # [T, J, 3]

        # MPJPE (root-aligned)
        p_aligned = p - p[:, :1, :]  # align to first joint (pelvis)
        g_aligned = g - g[:, :1, :]
        dist = np.sqrt(((p_aligned - g_aligned) ** 2).sum(-1))  # [T, J]
        mpjpe_all.append(dist.mean() * 1000)  # → mm

        # PA-MPJPE (per-frame Procrustes)
        pa_dists = []
        for t in range(T):
            p_frame = rigid_align(p[t], g[t])  # [J, 3]
            pa_dist = np.sqrt(((p_frame - g[t]) ** 2).sum(-1)).mean()
            pa_dists.append(pa_dist)
        pa_mpjpe_all.append(np.mean(pa_dists) * 1000)  # → mm

    return {
        "mpjpe": np.mean(mpjpe_all),
        "pa_mpjpe": np.mean(pa_mpjpe_all),
    }


# ──────────────────────────────────────────────────────────
# Collate: SOKE dataset returns 10-tuple
# ──────────────────────────────────────────────────────────
def collate_fn(batch):
    """
    SOKE Text2MotionDataset.__getitem__ returns:
      (text, poses[T,133], m_length, name, None, None, None, all_captions, None, src)
    """
    texts = [b[0] for b in batch]
    poses_list = [b[1] for b in batch]     # list of [T_i, 133]
    lengths = [b[2] for b in batch]
    srcs = [b[9] for b in batch]

    # Pad to T_max within batch
    T_max = max(lengths)
    pose_dim = poses_list[0].shape[-1]
    B = len(batch)

    padded = torch.zeros(B, T_max, pose_dim)
    for i, (p, l) in enumerate(zip(poses_list, lengths)):
        padded[i, :l] = p[:l]

    lengths = torch.tensor(lengths, dtype=torch.long)
    return texts, padded, lengths, srcs


# ──────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────
def train_epoch(model, tokenizer, criterion, dataloader, optimizer, scaler, device, epoch, args):
    model.train()
    total_loss = total_recon = total_vel = total_len = 0
    n_batches = 0
    t0 = time.time()

    for batch_idx, (texts, gt_poses, gt_lengths, srcs) in enumerate(dataloader):
        gt_poses = gt_poses.to(device)
        gt_lengths = gt_lengths.to(device)

        encoding = tokenizer(texts, padding=True, truncation=True,
                             max_length=args.max_text_len, return_tensors="pt")
        input_ids = encoding.input_ids.to(device)
        attention_mask = encoding.attention_mask.to(device)

        B, T_max = gt_poses.shape[:2]
        gt_mask = torch.arange(T_max, device=device).unsqueeze(0).expand(B, -1) < gt_lengths.unsqueeze(1)

        optimizer.zero_grad()
        with autocast(enabled=args.use_amp):
            pred_poses, pred_len = model(input_ids, attention_mask)
            # Trim pred to match GT T_max (pred is always args.t_max)
            pred_poses_trimmed = pred_poses[:, :T_max]
            losses = criterion(pred_poses_trimmed, gt_poses, pred_len, gt_lengths, gt_mask)

        if args.use_amp:
            scaler.scale(losses["loss"]).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses["loss"].backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        total_loss += losses["loss"].item()
        total_recon += losses["loss_recon"].item()
        total_vel += losses["loss_vel"].item()
        total_len += losses["loss_len"].item()
        n_batches += 1

        if (batch_idx + 1) % args.log_every == 0:
            elapsed = time.time() - t0
            print(f"  [{epoch}][{batch_idx+1}/{len(dataloader)}] "
                  f"loss={total_loss/n_batches:.4f} "
                  f"recon={total_recon/n_batches:.4f} "
                  f"vel={total_vel/n_batches:.4f} "
                  f"len={total_len/n_batches:.4f} "
                  f"({elapsed:.1f}s)")

    return {k: v / max(n_batches, 1) for k, v in
            {"loss": total_loss, "loss_recon": total_recon,
             "loss_vel": total_vel, "loss_len": total_len}.items()}


# ──────────────────────────────────────────────────────────
# Validation Loop (with FK + MPJPE)
# ──────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, tokenizer, criterion, dataloader, device, args, mean, std):
    model.eval()
    total_loss = total_recon = 0
    all_mpjpe = []
    all_pa_mpjpe = []
    n_batches = 0
    fk_count = 0

    mean_t = mean.to(device)
    std_t = std.to(device)

    for texts, gt_poses, gt_lengths, srcs in dataloader:
        gt_poses = gt_poses.to(device)
        gt_lengths = gt_lengths.to(device)

        encoding = tokenizer(texts, padding=True, truncation=True,
                             max_length=args.max_text_len, return_tensors="pt")
        input_ids = encoding.input_ids.to(device)
        attention_mask = encoding.attention_mask.to(device)

        B, T_max = gt_poses.shape[:2]
        gt_mask = torch.arange(T_max, device=device).unsqueeze(0).expand(B, -1) < gt_lengths.unsqueeze(1)

        pred_poses, pred_len = model(input_ids, attention_mask)
        pred_poses_trimmed = pred_poses[:, :T_max]
        losses = criterion(pred_poses_trimmed, gt_poses, pred_len, gt_lengths, gt_mask)

        total_loss += losses["loss"].item()
        total_recon += losses["loss_recon"].item()
        n_batches += 1

        # FK + MPJPE (do for limited batches to save time)
        if fk_count < args.fk_eval_batches:
            try:
                pred_joints, _ = feats2joints(pred_poses_trimmed, mean_t, std_t)
                gt_joints, _ = feats2joints(gt_poses, mean_t, std_t)
                metrics = compute_mpjpe_batch(pred_joints, gt_joints, gt_lengths.cpu().tolist())
                all_mpjpe.append(metrics["mpjpe"])
                all_pa_mpjpe.append(metrics["pa_mpjpe"])
            except Exception as e:
                print(f"  FK eval error: {e}")
            fk_count += 1

    results = {
        "loss": total_loss / max(n_batches, 1),
        "loss_recon": total_recon / max(n_batches, 1),
    }
    if all_mpjpe:
        results["mpjpe"] = np.mean(all_mpjpe)
        results["pa_mpjpe"] = np.mean(all_pa_mpjpe)

    return results


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Text2Sign POC Training")

    # Data paths (same as SOKE config)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--csl_root", type=str, required=True)
    parser.add_argument("--phoenix_root", type=str, required=True)
    parser.add_argument("--mean_path", type=str, required=True)
    parser.add_argument("--std_path", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, default="how2sign_csl_phoenix")

    # Model
    parser.add_argument("--mt5_name", type=str, default="google/mt5-base")
    parser.add_argument("--t_max", type=int, default=400)
    parser.add_argument("--pose_dim", type=int, default=133)
    parser.add_argument("--dropout", type=float, default=0.1)

    # LoRA
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Training
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--mt5_lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--max_text_len", type=int, default=128)
    parser.add_argument("--use_amp", action="store_true")

    # Loss
    parser.add_argument("--lambda_vel", type=float, default=0.5)
    parser.add_argument("--lambda_len", type=float, default=0.1)

    # Eval
    parser.add_argument("--fk_eval_batches", type=int, default=5,
                        help="Number of val batches to run FK eval on (slow)")

    # Output
    parser.add_argument("--output_dir", type=str, default="experiments/poc_v2")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--gpu_id", type=int, default=0)

    args = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)

    # ──── Data (using SOKE's Text2MotionDataset) ────
    print("Loading mean/std...")
    mean = torch.load(args.mean_path, map_location="cpu")
    std = torch.load(args.std_path, map_location="cpu")

    # 179D → 133D: same transform as _179_to_133 in load_data.py
    if mean.shape[-1] == 179:
        mean = mean[..., (3 + 3 * 11):]
        mean = torch.cat([mean[..., :-20], mean[..., -10:]], dim=-1)
        std = std[..., (3 + 3 * 11):]
        std = torch.cat([std[..., :-20], std[..., -10:]], dim=-1)
        print(f"  Trimmed mean/std: 179D → {mean.shape[-1]}D")

    print("Building datasets (SOKE Text2MotionDataset)...")
    train_dataset = Text2MotionDataset(
        data_root=args.data_root,
        split="train",
        mean=mean,
        std=std,
        max_motion_length=args.t_max,
        min_motion_length=40,
        unit_length=4,
        fps=20,
        dataset_name=args.dataset_name,
        csl_root=args.csl_root,
        phoenix_root=args.phoenix_root,
    )
    val_dataset = Text2MotionDataset(
        data_root=args.data_root,
        split="val",
        mean=mean,
        std=std,
        max_motion_length=args.t_max,
        min_motion_length=40,
        unit_length=4,
        fps=20,
        dataset_name=args.dataset_name,
        csl_root=args.csl_root,
        phoenix_root=args.phoenix_root,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=True,
    )

    # ──── Model ────
    print("Building model...")
    model = Text2SignPOC(
        mt5_name=args.mt5_name,
        t_max=args.t_max,
        pose_dim=args.pose_dim,
        dropout=args.dropout,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    ).to(device)
    model.get_trainable_params_info()
    tokenizer = model.tokenizer

    criterion = Text2SignLoss(
        pose_dim=args.pose_dim,
        lambda_vel=args.lambda_vel,
        lambda_len=args.lambda_len,
    ).to(device)

    # ──── Optimizer (separate LR for LoRA vs heads) ────
    lora_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "mt5" in name:
            lora_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": args.mt5_lr},
        {"params": head_params, "lr": args.lr},
    ], betas=(0.9, 0.99), weight_decay=0.01)

    print(f"Optimizer: LoRA params={len(lora_params)}, Head params={len(head_params)}")

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return epoch / max(args.warmup_epochs, 1)
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler(enabled=args.use_amp)

    # ──── Training ────
    best_val_loss = float("inf")
    best_mpjpe = float("inf")
    print(f"\nTrain: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")
    print(f"Starting training: {args.epochs} epochs\n")

    for epoch in range(1, args.epochs + 1):
        print(f"{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}  lr={scheduler.get_last_lr()[-1]:.6f}")
        print(f"{'='*60}")

        train_metrics = train_epoch(
            model, tokenizer, criterion, train_loader,
            optimizer, scaler, device, epoch, args,
        )
        val_metrics = validate(
            model, tokenizer, criterion, val_loader,
            device, args, mean, std,
        )
        scheduler.step()

        # ──── Logging ────
        print(f"\n  [Train] loss={train_metrics['loss']:.4f} "
              f"recon={train_metrics['loss_recon']:.4f} "
              f"vel={train_metrics['loss_vel']:.4f} "
              f"len={train_metrics['loss_len']:.4f}")

        val_msg = (f"  [Val]   loss={val_metrics['loss']:.4f} "
                   f"recon={val_metrics['loss_recon']:.4f}")
        if "mpjpe" in val_metrics:
            val_msg += (f"  MPJPE={val_metrics['mpjpe']:.2f}mm "
                        f"PA-MPJPE={val_metrics['pa_mpjpe']:.2f}mm")
        print(val_msg)

        # ──── Save best (by val loss) ────
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            ckpt_path = os.path.join(args.output_dir, "checkpoints", "best_loss.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "args": vars(args),
            }, ckpt_path)
            print(f"  ★ Best val_loss={best_val_loss:.4f} → {ckpt_path}")

        # ──── Save best (by MPJPE) ────
        if "mpjpe" in val_metrics and val_metrics["mpjpe"] < best_mpjpe:
            best_mpjpe = val_metrics["mpjpe"]
            ckpt_path = os.path.join(args.output_dir, "checkpoints", "best_mpjpe.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_mpjpe": best_mpjpe,
                "args": vars(args),
            }, ckpt_path)
            print(f"  ★ Best MPJPE={best_mpjpe:.2f}mm → {ckpt_path}")

        # ──── Periodic save ────
        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, "checkpoints", f"epoch_{epoch:04d}.pt")
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict()}, ckpt_path)

        print()

    print(f"Done. Best val_loss={best_val_loss:.4f}, Best MPJPE={best_mpjpe:.2f}mm")


if __name__ == "__main__":
    main()