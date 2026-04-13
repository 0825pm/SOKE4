"""
Precompute pose latents from frozen HoT-QFormer AE encoder.

Saves per-split: {name: {"latent": (32, 256), "length": int, "src": str}}

Usage:
    python precompute_pose_latents.py \
        --ae_checkpoint experiments/mgpt/HoT_QFormer_AE/checkpoints/last.ckpt \
        --data_root /home/user/Projects/research/LG-Tok/data \
        --output_dir /home/user/Projects/research/LG-Tok/data \
        --gpu 0
"""

import os
import argparse
import torch
from tqdm import tqdm

_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, 'weights_only': kw.get('weights_only', False)})
torch.backends.cudnn.enabled = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ae_checkpoint', type=str, required=True)
    parser.add_argument('--data_root', type=str, default='/home/user/Projects/research/LG-Tok/data')
    parser.add_argument('--output_dir', type=str, default='/home/user/Projects/research/LG-Tok/data')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--fp16', action='store_true')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- Load AE ----
    print(f"[1/3] Loading AE from {args.ae_checkpoint}")
    from hot_qformer_ae_cl import HoTQFormerAE_CL

    ae = HoTQFormerAE_CL(motion_dim=133, embed_dim=256, num_queries=32)
    ckpt = torch.load(args.ae_checkpoint, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)

    cleaned = {}
    for k, v in sd.items():
        new_key = k.replace('autoencoder.', '')
        if new_key.endswith('_transformer.pos_embed'):
            new_key = new_key.replace('.pos_embed', '.temporal_pos_embed')
        cleaned[new_key] = v

    ae.load_state_dict(cleaned, strict=False)
    ae.eval().to(device)
    for p in ae.parameters():
        p.requires_grad = False
    print(f"  Loaded.")

    # ---- Paths ----
    data_root = args.data_root
    h2s_root = os.path.join(data_root, 'How2Sign')
    csl_root = os.path.join(data_root, 'CSL-Daily')
    phoenix_root = os.path.join(data_root, 'Phoenix_2014T')

    mean_path = os.path.join(csl_root, 'mean.pt')
    std_path = os.path.join(csl_root, 'std.pt')
    print(f"  mean: {mean_path}")
    print(f"  std: {std_path}")

    mean = torch.load(mean_path)
    std = torch.load(std_path)
    mean = mean[(3 + 3 * 11):]
    mean = torch.cat([mean[:-20], mean[-10:]], dim=0)
    std = std[(3 + 3 * 11):]
    std = torch.cat([std[:-20], std[-10:]], dim=0)

    # ---- Process each split separately ----
    from mGPT.data.humanml.dataset_m_vq_sign import H2SMotionDatasetVQ
    from mGPT.data.utils import humanml3d_collate
    from torch.utils.data import DataLoader

    for split in ['train', 'val', 'test']:
        print(f"\n[2/3] Processing {split}...")
        output_path = os.path.join(args.output_dir, f'pose_latents_{split}.pt')

        try:
            ds = H2SMotionDatasetVQ(
                data_root=h2s_root, split=split,
                mean=mean, std=std,
                max_motion_length=400, min_motion_length=40,
                win_size=64, dataset_name='how2sign_csl_phoenix',
                unit_length=4, csl_root=csl_root, phoenix_root=phoenix_root,
            )
        except Exception as e:
            print(f"  Skip {split}: {e}")
            continue

        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=8, collate_fn=humanml3d_collate, drop_last=False,
        )

        latents = {}
        for batch in tqdm(loader, desc=f"  {split}"):
            motion = batch['motion'].to(device)
            lengths = batch['length']
            names = batch.get('name', [])
            srcs = batch.get('src', [])

            with torch.no_grad():
                latent = ae.encode(motion, lengths)

            for i in range(latent.shape[0]):
                name = names[i] if i < len(names) else f"{split}_{len(latents)}"
                src = srcs[i] if i < len(srcs) else 'unknown'
                length = lengths[i].item() if isinstance(lengths[i], torch.Tensor) else lengths[i]

                feat = latent[i].cpu()
                if args.fp16:
                    feat = feat.half()

                latents[name] = {
                    'latent': feat,
                    'length': length,
                    'src': src,
                }

        print(f"  {len(latents)} samples → {output_path}")
        torch.save(latents, output_path)

    print("\n[3/3] Done!")


if __name__ == '__main__':
    main()