"""
Dataset for Rectified Flow training.

Loads precomputed:
  - text features: {name: (S, 1024)} from mBart
  - pose latents:  {name: {"latent": (32, 256), "length": int, "src": str}} from AE

Returns paired (text_feat, pose_latent, length) per sample.
"""

import torch
from torch.utils.data import Dataset, DataLoader


class FlowDataset(Dataset):
    """Paired text-pose dataset from precomputed features."""

    def __init__(self, text_cache_path, pose_cache_path, split='train',
                 max_text_len=64):
        super().__init__()
        self.max_text_len = max_text_len

        # Load caches
        text_cache = torch.load(text_cache_path, map_location='cpu', weights_only=False)
        pose_cache = torch.load(pose_cache_path, map_location='cpu', weights_only=False)

        # Find intersection of keys (samples that have both text and pose)
        text_keys = set(text_cache.keys())
        pose_keys = set(pose_cache.keys())
        common = sorted(text_keys & pose_keys)

        # Filter by split if pose_cache has split info
        # SOKE datasets use 'train/', 'val/', 'test/' prefixes sometimes
        # but H2SMotionDatasetVQ doesn't — all samples are in flat namespace
        # We rely on which samples appear in the cache (precomputed per split)
        self.samples = []
        for name in common:
            pose_entry = pose_cache[name]
            text_feat = text_cache[name]  # (S, 1024)
            pose_latent = pose_entry['latent']  # (32, 256)
            length = pose_entry['length']
            src = pose_entry.get('src', 'unknown')

            self.samples.append({
                'name': name,
                'text_feat': text_feat.float(),
                'pose_latent': pose_latent.float(),
                'length': length,
                'src': src,
            })

        print(f"[FlowDataset] {len(self.samples)} samples "
              f"(text: {len(text_keys)}, pose: {len(pose_keys)}, common: {len(common)})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        text_feat = s['text_feat']       # (S, 1024)
        pose_latent = s['pose_latent']   # (32, 256)

        # Truncate text if needed
        if text_feat.shape[0] > self.max_text_len:
            text_feat = text_feat[:self.max_text_len]

        return {
            'text_feat': text_feat,
            'pose_latent': pose_latent,
            'length': s['length'],
            'name': s['name'],
            'src': s['src'],
        }


def flow_collate(batch):
    """Collate with padding for variable-length text features."""
    max_text_len = max(b['text_feat'].shape[0] for b in batch)
    text_dim = batch[0]['text_feat'].shape[1]

    text_feats = torch.zeros(len(batch), max_text_len, text_dim)
    text_mask = torch.zeros(len(batch), max_text_len, dtype=torch.bool)
    pose_latents = torch.stack([b['pose_latent'] for b in batch])  # (B, 32, 256)

    for i, b in enumerate(batch):
        s_len = b['text_feat'].shape[0]
        text_feats[i, :s_len] = b['text_feat']
        text_mask[i, :s_len] = True

    return {
        'text_feat': text_feats,       # (B, S_max, 1024)
        'text_mask': text_mask,         # (B, S_max)
        'pose_latent': pose_latents,    # (B, 32, 256)
        'length': [b['length'] for b in batch],
        'name': [b['name'] for b in batch],
        'src': [b['src'] for b in batch],
    }
