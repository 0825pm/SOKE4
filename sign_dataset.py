"""
Sign Language Dataset for LG-Tok Tokenizer Training.

Wraps SOKE's data loading infrastructure to produce LG-Tok compatible outputs:
    __getitem__ → (motion [T_padded, 133], m_length, tagged_text)

The tagged_text includes language info: "en_XX|||The person signs hello"
This is parsed by MBartTextWrapper to set correct mBart language tokens.

Two modes:
  A) Direct mode: loads from SOKE's Text2MotionDatasetToken (requires SOKE data setup)
  B) File mode: loads from precomputed .npy motion files + annotation JSONs

Usage:
    dataset = SignMotionDataset(opt, mean, std, split='train')
    motion, m_length, text = dataset[0]
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils import data
from os.path import join as pjoin

from mbart_text_wrapper import tag_text, LANG_MAP


class SignMotionDataset(data.Dataset):
    """
    Sign language motion dataset for LG-Tok tokenizer training.
    
    Loads SOKE-format data: SMPL-X 133-dim (43 body + 45 lhand + 45 rhand).
    Returns (motion, m_length, tagged_text) matching LG-Tok's MotionDataset interface.
    """
    
    def __init__(
        self,
        data_root,         # e.g., ./data/How2Sign
        split='train',
        mean=None,
        std=None,
        max_motion_length=400,
        min_motion_length=40,
        unit_length=8,     # LG-Tok default: 8 (temporal compression factor)
        dataset_name='how2sign_csl_phoenix',
        csl_root='./data/CSL-Daily',
        phoenix_root='./data/Phoenix_2014T',
    ):
        self.data_root = data_root
        self.split = split
        self.max_motion_length = max_motion_length
        self.min_motion_length = min_motion_length
        self.unit_length = unit_length
        
        # Load mean/std for Z-normalization
        if mean is not None:
            self.mean = mean if isinstance(mean, np.ndarray) else np.load(mean)
            self.std = std if isinstance(std, np.ndarray) else np.load(std)
        else:
            # Default: load from CSL-Daily (SOKE convention)
            self.mean = np.load(pjoin(csl_root, 'mean.pt')).numpy() if pjoin(csl_root, 'mean.pt').endswith('.pt') else np.load(pjoin(csl_root, 'mean.npy'))
            self.std = np.load(pjoin(csl_root, 'std.pt')).numpy() if pjoin(csl_root, 'std.pt').endswith('.pt') else np.load(pjoin(csl_root, 'std.npy'))
        
        # Handle torch tensor mean/std
        if isinstance(self.mean, torch.Tensor):
            self.mean = self.mean.numpy()
        if isinstance(self.std, torch.Tensor):
            self.std = self.std.numpy()
        
        # Load all data
        self.data_list = []
        self._load_data(dataset_name, data_root, csl_root, phoenix_root)
        
        print(f"[SignMotionDataset] {split}: {len(self.data_list)} samples loaded")
    
    def _load_data(self, dataset_name, data_root, csl_root, phoenix_root):
        """Load from SOKE's annotation structure."""
        
        datasets_to_load = []
        if 'how2sign' in dataset_name:
            datasets_to_load.append(('how2sign', data_root))
        if 'csl' in dataset_name:
            datasets_to_load.append(('csl', csl_root))
        if 'phoenix' in dataset_name:
            datasets_to_load.append(('phoenix', phoenix_root))
        
        for src, root in datasets_to_load:
            self._load_single_dataset(src, root)
    
    def _load_single_dataset(self, src, root):
        """Load a single dataset (how2sign/csl/phoenix) from SOKE structure."""
        
        # SOKE stores annotations as JSON or text files
        # Try multiple possible annotation formats
        
        # Format 1: SOKE's all_data JSON (if available)
        json_path = pjoin(root, f'{self.split}_annotations.json')
        if os.path.exists(json_path):
            self._load_from_json(json_path, src, root)
            return
        
        # Format 2: SOKE's split file + motion dir + text dir
        split_file = pjoin(root, f'{self.split}.txt')
        motion_dir = pjoin(root, 'motions')
        text_dir = pjoin(root, 'texts')
        
        # Try alternative motion dir names
        for mdir in ['motions', 'motion', 'new_joint_vecs', 'smplx_poses']:
            if os.path.isdir(pjoin(root, mdir)):
                motion_dir = pjoin(root, mdir)
                break
        
        for tdir in ['texts', 'text']:
            if os.path.isdir(pjoin(root, tdir)):
                text_dir = pjoin(root, tdir)
                break
        
        if os.path.exists(split_file) and os.path.isdir(motion_dir):
            self._load_from_split_file(split_file, motion_dir, text_dir, src)
            return
        
        # Format 3: Direct listing of .npy files
        npy_dir = pjoin(root, 'smplx_poses', self.split)
        if os.path.isdir(npy_dir):
            self._load_from_npy_dir(npy_dir, src, root)
            return
        
        print(f"  [WARN] Could not find data for {src} at {root}")
    
    def _load_from_json(self, json_path, src, root):
        """Load from a JSON annotation file."""
        with open(json_path, 'r') as f:
            annotations = json.load(f)
        
        count = 0
        for item in annotations:
            motion_path = pjoin(root, item['motion_path']) if not os.path.isabs(item['motion_path']) else item['motion_path']
            if not os.path.exists(motion_path):
                continue
            
            motion = np.load(motion_path)
            if len(motion) < self.min_motion_length or len(motion) > self.max_motion_length * 2:
                continue
            if np.isnan(motion).any():
                continue
            
            text = item.get('text', item.get('caption', ''))
            if not text:
                continue
            
            self.data_list.append({
                'motion': motion,
                'length': len(motion),
                'text': text if isinstance(text, list) else [text],
                'src': src,
                'name': item.get('name', f'{src}_{count}'),
            })
            count += 1
        
        print(f"  Loaded {count} samples from {json_path}")
    
    def _load_from_split_file(self, split_file, motion_dir, text_dir, src):
        """Load from SOKE's split file + motion/text directories."""
        with open(split_file, 'r') as f:
            names = [line.strip() for line in f if line.strip()]
        
        count = 0
        for name in names:
            # Load motion
            motion_path = pjoin(motion_dir, name + '.npy')
            if not os.path.exists(motion_path):
                continue
            
            motion = np.load(motion_path)
            if len(motion) < self.min_motion_length or len(motion) > self.max_motion_length * 2:
                continue
            if np.isnan(motion).any():
                continue
            
            # Load text
            text_list = []
            text_path = pjoin(text_dir, name + '.txt')
            if os.path.exists(text_path):
                with open(text_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if '#' in line:
                            caption = line.split('#')[0].strip()
                        else:
                            caption = line
                        if caption:
                            text_list.append(caption)
            
            if not text_list:
                continue
            
            self.data_list.append({
                'motion': motion,
                'length': len(motion),
                'text': text_list,
                'src': src,
                'name': name,
            })
            count += 1
        
        print(f"  Loaded {count} samples from {split_file}")
    
    def _load_from_npy_dir(self, npy_dir, src, root):
        """Load from a directory of .npy motion files."""
        count = 0
        for fname in sorted(os.listdir(npy_dir)):
            if not fname.endswith('.npy'):
                continue
            
            name = fname[:-4]
            motion = np.load(pjoin(npy_dir, fname))
            
            if len(motion) < self.min_motion_length or len(motion) > self.max_motion_length * 2:
                continue
            if np.isnan(motion).any():
                continue
            
            # Try to find corresponding text
            text_list = []
            for tdir in ['texts', 'text']:
                text_path = pjoin(root, tdir, name + '.txt')
                if os.path.exists(text_path):
                    with open(text_path, 'r') as f:
                        for line in f:
                            cap = line.strip().split('#')[0].strip() if '#' in line.strip() else line.strip()
                            if cap:
                                text_list.append(cap)
                    break
            
            if not text_list:
                text_list = [f"sign language motion {name}"]  # fallback
            
            self.data_list.append({
                'motion': motion,
                'length': len(motion),
                'text': text_list,
                'src': src,
                'name': name,
            })
            count += 1
        
        print(f"  Loaded {count} samples from {npy_dir}")
    
    def inv_transform(self, data):
        """Inverse Z-normalization."""
        return data * self.std + self.mean
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, item):
        data = self.data_list[item]
        motion = data['motion'].copy()
        m_length = data['length']
        src = data['src']
        
        # Random caption selection
        text = random.choice(data['text'])
        
        # Align length to unit_length (LG-Tok convention)
        m_length = min(m_length, self.max_motion_length)
        m_length = (m_length // self.unit_length) * self.unit_length
        
        if m_length <= 0:
            m_length = self.unit_length
        
        # Random crop if motion is longer
        if len(motion) > m_length:
            idx = random.randint(0, len(motion) - m_length)
            motion = motion[idx:idx + m_length]
        else:
            motion = motion[:m_length]
        
        # Z-normalization
        motion = motion[:, :self.mean.shape[0]]
        motion = (motion - self.mean) / self.std
        
        # Pad to max_motion_length
        if m_length < self.max_motion_length:
            pad = np.zeros((self.max_motion_length - m_length, motion.shape[1]))
            motion = np.concatenate([motion, pad], axis=0)
        
        # Tag text with language code for mBart
        tagged_text = tag_text(text, src)
        
        return motion, m_length, tagged_text


class SignMotionDatasetSOKE(data.Dataset):
    """
    Alternative: wraps SOKE's existing Text2MotionDatasetToken directly.
    Use this if SOKE's data infrastructure is already set up.
    
    Requires: SOKE's mGPT.data module to be importable.
    
    Returns same interface: (motion, m_length, tagged_text)
    """
    
    def __init__(self, soke_dataset, mean, std, max_motion_length=400, unit_length=8):
        """
        Args:
            soke_dataset: Instance of SOKE's Text2MotionDatasetToken
            mean, std: for normalization
        """
        self.base = soke_dataset
        self.mean = mean if isinstance(mean, np.ndarray) else mean.numpy()
        self.std = std if isinstance(std, np.ndarray) else std.numpy()
        self.max_motion_length = max_motion_length
        self.unit_length = unit_length
    
    def __len__(self):
        return len(self.base)
    
    def __getitem__(self, item):
        result = self.base[item]
        # SOKE returns: (text/name, motion, m_length, name, ..., src)
        # The exact positions depend on the dataset class
        
        # Get actual text caption from all_data
        data_idx = item % len(self.base.all_data)
        sample = self.base.all_data[data_idx]
        
        text = sample.get('text', '')
        if isinstance(text, list):
            text = random.choice(text)
        
        src = sample.get('src', 'how2sign')
        motion = result[1]  # position 1 is motion in SOKE
        m_length = result[2]  # position 2 is length
        
        # Convert to numpy if tensor
        if isinstance(motion, torch.Tensor):
            motion = motion.numpy()
        if isinstance(m_length, torch.Tensor):
            m_length = m_length.item()
        
        # Align to unit_length
        m_length = min(m_length, self.max_motion_length)
        m_length = (m_length // self.unit_length) * self.unit_length
        if m_length <= 0:
            m_length = self.unit_length
        
        # Pad
        if isinstance(motion, np.ndarray) and len(motion.shape) == 2:
            if motion.shape[0] < self.max_motion_length:
                pad = np.zeros((self.max_motion_length - motion.shape[0], motion.shape[1]))
                motion = np.concatenate([motion, pad], axis=0)
        
        tagged_text = tag_text(text, src)
        
        return motion, m_length, tagged_text
