"""
Motion Code 분포 분석 스크립트
===============================
get_motion_code.py / get_motion_code_fsq.py로 생성된 코드 파일들을
train/val(dev)/test 별, 데이터셋(how2sign/csl/phoenix) 별로 분포를 파악한다.

원리:
  1. 각 데이터셋의 annotation 파일(CSV/pickle)을 split별로 로드하여 name 목록 확보
  2. CODE_PATH 디렉토리의 .npy 파일들을 스캔
  3. annotation의 name과 매칭하여 split 귀속 판별
  4. 코드 shape, codebook 사용 분포, 토큰 길이 등 통계 출력

Usage:
    python analyze_code_distribution.py \
        --code_dir /path/to/TOKENS_FSQ_h2s_csl_phoenix \
        --h2s_root /path/to/How2Sign \
        --csl_root /path/to/CSL-Daily \
        --phoenix_root /path/to/Phoenix_2014T

    # 코드 디렉토리만 있어도 기본 분포 확인 가능 (split 매핑 없이)
    python analyze_code_distribution.py \
        --code_dir /path/to/TOKENS_FSQ_h2s_csl_phoenix
"""

import os
import sys
import argparse
import numpy as np
from glob import glob
from collections import defaultdict, Counter
from tqdm import tqdm
import pickle
import gzip
import json

# how2sign bad ids (from dataset_t2m_token.py)
BAD_H2S_IDS = {
    '0DU7wWLK-QU_0-8-rgb_front', '0ICZi26jdaQ_28-5-rgb_front',
    '0vNfEYst_tQ_11-8-rgb_front', '13X0vEMNm7M_8-5-rgb_front',
    '14weIYQswlE_23-8-rgb_front', '1B56XMJ-j1Q_13-8-rgb_front',
    '1P0oKY4FNyI_0-8-rgb_front', '1dpRaxOTfZs_0-8-rgb_front',
    '1ei1kVTw23A_29-8-rgb_front', '1spCnuBmWYk_0-8-rgb_front',
    '2-vXO7MMLJc_0-5-rgb_front', '21PbS6wnHtY_0-5-rgb_front',
    '3tyfxL2wO-M_0-8-rgb_front', 'BpYDl3AO4B8_0-1-rgb_front',
    'CH7AviIr0-0_14-8-rgb_front', 'CJ8RyW9pzKU_6-8-rgb_front',
    'D0T7ho08Q3o_25-2-rgb_front', 'Db5SUQvNsHc_18-1-rgb_front',
    'Eh697LCFjTw_0-3-rgb_front', 'F-p1IdedNbg_23-8-rgb_front',
    'aUBQCNegrYc_13-1-rgb_front', 'cvn7htBA8Xc_9-8-rgb_front',
    'czBrBQgZIuc_19-5-rgb_front', 'dbSAB8F8GYc_11-9-rgb_front',
    'doMosV-zfCI_7-2-rgb_front', 'dvBdWGLzayI_10-8-rgb_front',
    'eBrlZcccILg_26-3-rgb_front', '39FN42e41r0_17-1-rgb_front',
    'a4Nxq0QV_WA_9-3-rgb_front', 'fzrJBu2qsM8_11-8-rgb_front',
    'g3Cc_1-V31U_12-3-rgb_front',
}


# ============================================================================
# Annotation Loaders - split별 name 목록 구축
# ============================================================================

def load_h2s_names_by_split(h2s_root):
    """How2Sign: CSV 기반으로 split별 SENTENCE_NAME 목록 반환"""
    import pandas as pd
    
    split_names = {}
    for split in ['train', 'val', 'test']:
        csv_path = os.path.join(h2s_root, split, 're_aligned',
                                f'how2sign_realigned_{split}_preprocessed_fps.csv')
        if not os.path.exists(csv_path):
            print(f"  [WARN] H2S CSV not found: {csv_path}")
            continue
        
        df = pd.read_csv(csv_path)
        # 30초 이상 제거 (dataset_t2m_token.py와 동일 로직)
        df['DURATION'] = df['END_REALIGNED'] - df['START_REALIGNED']
        df = df[df['DURATION'] < 30].reset_index(drop=True)
        
        names = set(df['SENTENCE_NAME'].tolist()) - BAD_H2S_IDS
        split_names[split] = names
        print(f"  H2S {split}: {len(names)} samples (from CSV)")
    
    return split_names


def load_csl_names_by_split(csl_root):
    """CSL: gzip pickle 기반으로 split별 name 목록 반환"""
    split_names = {}
    for split in ['train', 'val', 'test']:
        if split == 'train':
            ann_path = os.path.join(csl_root, 'csl_clean.train')
        else:
            ann_path = os.path.join(csl_root, f'csl_clean.{split}')
        
        if not os.path.exists(ann_path):
            print(f"  [WARN] CSL annotation not found: {ann_path}")
            continue
        
        with gzip.open(ann_path, 'rb') as f:
            ann = pickle.load(f)
        
        names = set()
        for item in ann:
            if isinstance(item, dict) and 'name' in item:
                names.add(item['name'])
            elif isinstance(item, str):
                names.add(item)
        
        split_names[split] = names
        print(f"  CSL {split}: {len(names)} samples (from pickle)")
    
    return split_names


def load_phoenix_names_by_split(phoenix_root):
    """Phoenix: gzip pickle 기반 (val -> phoenix14t.dev)"""
    split_names = {}
    for split in ['train', 'val', 'test']:
        if split == 'val':
            ann_path = os.path.join(phoenix_root, 'phoenix14t.dev')
        else:
            ann_path = os.path.join(phoenix_root, f'phoenix14t.{split}')
        
        if not os.path.exists(ann_path):
            print(f"  [WARN] Phoenix annotation not found: {ann_path}")
            continue
        
        with gzip.open(ann_path, 'rb') as f:
            ann = pickle.load(f)
        
        names = set()
        for item in ann:
            if isinstance(item, dict) and 'name' in item:
                names.add(item['name'])
            elif isinstance(item, str):
                names.add(item)
        
        split_names[split] = names
        print(f"  Phoenix {split}: {len(names)} samples (from pickle)")
    
    return split_names


# ============================================================================
# Code File Scanner
# ============================================================================

def scan_code_files(code_dir):
    """
    CODE_PATH 디렉토리 스캔. 구조:
      {code_dir}/how2sign/{name}.npy
      {code_dir}/csl/{name}.npy
      {code_dir}/phoenix/{name}.npy
    
    또는 get_motion_code_qformer.py 스타일:
      {code_dir}/How2Sign/{split}/{name}.npy
      {code_dir}/CSL-Daily/codes/{name}.npy
      {code_dir}/Phoenix_2014T/{split}/{name}.npy
    """
    dataset_files = defaultdict(list)  # dataset -> [(name, filepath), ...]
    
    # 먼저 디렉토리 구조 확인
    if not os.path.exists(code_dir):
        print(f"ERROR: Code directory not found: {code_dir}")
        sys.exit(1)
    
    subdirs = [d for d in os.listdir(code_dir) if os.path.isdir(os.path.join(code_dir, d))]
    print(f"\n  Code dir subdirectories: {subdirs}")
    
    # src 이름 매핑 (다양한 디렉토리 이름 처리)
    src_map = {
        'how2sign': 'how2sign',
        'How2Sign': 'how2sign',
        'h2s': 'how2sign',
        'csl': 'csl',
        'CSL-Daily': 'csl',
        'csl-daily': 'csl',
        'phoenix': 'phoenix',
        'Phoenix_2014T': 'phoenix',
        'phoenix14t': 'phoenix',
    }
    
    for subdir in subdirs:
        src = src_map.get(subdir, subdir.lower())
        subdir_path = os.path.join(code_dir, subdir)
        
        # .npy 파일 재귀 탐색
        for root, dirs, files in os.walk(subdir_path):
            for f in files:
                if f.endswith('.npy'):
                    # name = 상위 데이터셋 폴더 기준 상대 경로 (.npy 제거)
                    # e.g., phoenix/train/xxx.npy → "train/xxx"
                    fpath = os.path.join(root, f)
                    rel = os.path.relpath(fpath, subdir_path)
                    name = rel[:-4]  # remove .npy, keeps "train/xxx" or just "xxx"
                    dataset_files[src].append((name, fpath))
    
    return dataset_files


# ============================================================================
# Code Statistics
# ============================================================================

def analyze_codes(filepaths, max_samples=None):
    """
    .npy 코드 파일들을 로드하여 통계 수집
    Returns: dict with stats (including full frequency counters)
    """
    body_codes = []
    lhand_codes = []
    rhand_codes = []
    token_lengths = []
    shapes = Counter()
    errors = 0
    
    files = filepaths[:max_samples] if max_samples else filepaths
    
    for fpath in files:
        try:
            codes = np.load(fpath, allow_pickle=True)
            shapes[str(codes.shape)] += 1
            
            if codes.ndim == 2 and codes.shape[-1] == 3:
                token_lengths.append(codes.shape[0])
                body_codes.extend(codes[:, 0].astype(int).tolist())
                lhand_codes.extend(codes[:, 1].astype(int).tolist())
                rhand_codes.extend(codes[:, 2].astype(int).tolist())
            elif codes.ndim == 2 and codes.shape[0] == 3:
                token_lengths.append(codes.shape[1])
                body_codes.extend(codes[0].astype(int).tolist())
                lhand_codes.extend(codes[1].astype(int).tolist())
                rhand_codes.extend(codes[2].astype(int).tolist())
            elif codes.ndim == 3 and codes.shape[-1] == 3:
                codes = codes[0]
                token_lengths.append(codes.shape[0])
                body_codes.extend(codes[:, 0].astype(int).tolist())
                lhand_codes.extend(codes[:, 1].astype(int).tolist())
                rhand_codes.extend(codes[:, 2].astype(int).tolist())
            elif codes.ndim == 1:
                token_lengths.append(len(codes))
            else:
                pass
        except Exception as e:
            errors += 1
    
    stats = {
        'num_files': len(files),
        'errors': errors,
        'shapes': dict(shapes),
        'token_lengths': np.array(token_lengths) if token_lengths else np.array([]),
    }
    
    def compute_part_stats(arr):
        counter = Counter(arr.tolist())
        codebook_size = int(arr.max() + 1)
        # Full frequency array (index = token ID, value = count)
        freq = np.zeros(codebook_size, dtype=int)
        for tid, cnt in counter.items():
            freq[tid] = cnt
        # Normalize to probability
        prob = freq / freq.sum() if freq.sum() > 0 else freq.astype(float)
        # Entropy
        entropy = -np.sum(prob[prob > 0] * np.log2(prob[prob > 0]))
        max_entropy = np.log2(codebook_size) if codebook_size > 0 else 0
        # Utilization
        used = np.count_nonzero(freq)
        dead = codebook_size - used
        # Gini coefficient (inequality measure)
        sorted_freq = np.sort(freq)
        n = len(sorted_freq)
        idx = np.arange(1, n + 1)
        gini = (2 * np.sum(idx * sorted_freq) / (n * np.sum(sorted_freq)) - (n + 1) / n) if np.sum(sorted_freq) > 0 else 0
        # Percentile concentration
        sorted_desc = np.sort(freq)[::-1]
        cumsum = np.cumsum(sorted_desc)
        total = cumsum[-1]
        top10pct_idx = max(1, codebook_size // 10)
        top10pct_share = cumsum[top10pct_idx - 1] / total * 100 if total > 0 else 0
        
        return {
            'unique': used,
            'dead': dead,
            'min': int(arr.min()),
            'max': int(arr.max()),
            'codebook_size': codebook_size,
            'total_tokens': int(freq.sum()),
            'freq': freq,              # full frequency array
            'prob': prob,              # probability distribution
            'counter': counter,        # Counter object
            'entropy': float(entropy),
            'max_entropy': float(max_entropy),
            'entropy_ratio': float(entropy / max_entropy) if max_entropy > 0 else 0,
            'gini': float(gini),
            'top10pct_share': float(top10pct_share),
        }
    
    if body_codes:
        stats['body'] = compute_part_stats(np.array(body_codes))
        stats['lhand'] = compute_part_stats(np.array(lhand_codes))
        stats['rhand'] = compute_part_stats(np.array(rhand_codes))
    
    return stats


# ============================================================================
# Pretty Printers
# ============================================================================

def print_split_table(dataset_name, split_counts, total_codes):
    """Split별 파일 수 테이블"""
    print(f"\n  {'Split':<10} {'Files':>8} {'Pct':>8}")
    print(f"  {'-'*28}")
    for split in ['train', 'val', 'test', 'unmatched']:
        cnt = split_counts.get(split, 0)
        if cnt > 0:
            pct = cnt / total_codes * 100 if total_codes > 0 else 0
            label = split if split != 'unmatched' else '⚠ unmatched'
            print(f"  {label:<10} {cnt:>8,} {pct:>7.1f}%")
    print(f"  {'-'*28}")
    print(f"  {'Total':<10} {total_codes:>8,}")


def print_code_stats(stats, label=""):
    """코드 통계 출력 (요약)"""
    if label:
        print(f"\n  === {label} ===")
    
    print(f"  Files: {stats['num_files']:,}, Errors: {stats['errors']}")
    
    # Shape을 간결하게 (상위 5개만)
    top_shapes = sorted(stats['shapes'].items(), key=lambda x: -x[1])[:5]
    shape_str = ", ".join(f"{s}×{c}" for s, c in top_shapes)
    if len(stats['shapes']) > 5:
        shape_str += f" ... (+{len(stats['shapes'])-5} more)"
    print(f"  Shapes: {shape_str}")
    
    tl = stats['token_lengths']
    if len(tl) > 0:
        print(f"  Token lengths: min={tl.min()}, max={tl.max()}, "
              f"mean={tl.mean():.1f}, std={tl.std():.1f}")
        if (tl == tl[0]).all():
            print(f"  → Fixed length: {tl[0]} tokens/sample")


def print_token_distribution(stats, label="", top_k=10, bottom_k=5):
    """토큰 ID별 상세 분포 출력"""
    for part in ['body', 'lhand', 'rhand']:
        if part not in stats:
            continue
        s = stats[part]
        cb_size = s['codebook_size']
        freq = s['freq']
        total = s['total_tokens']
        
        print(f"\n  ┌─ {part.upper()} (codebook={cb_size}, total_tokens={total:,}) ─┐")
        print(f"  │ Used: {s['unique']}/{cb_size} ({s['unique']/cb_size*100:.1f}%)  "
              f"Dead: {s['dead']} ({s['dead']/cb_size*100:.1f}%)")
        print(f"  │ Entropy: {s['entropy']:.2f} / {s['max_entropy']:.2f} bits "
              f"({s['entropy_ratio']*100:.1f}% of max)")
        print(f"  │ Gini: {s['gini']:.3f} (0=uniform, 1=concentrated)")
        print(f"  │ Top 10% tokens account for {s['top10pct_share']:.1f}% of usage")
        
        # Top-K most used tokens
        sorted_tokens = sorted(s['counter'].items(), key=lambda x: -x[1])
        print(f"  │")
        print(f"  │ Top {top_k} most used tokens:")
        print(f"  │   {'ID':>5} {'Count':>8} {'%':>7}  Bar")
        print(f"  │   {'─'*40}")
        max_cnt = sorted_tokens[0][1] if sorted_tokens else 1
        for tid, cnt in sorted_tokens[:top_k]:
            pct = cnt / total * 100
            bar_len = int(cnt / max_cnt * 25)
            bar = "█" * bar_len
            print(f"  │   {tid:>5} {cnt:>8,} {pct:>6.2f}%  {bar}")
        
        # Bottom-K least used (non-zero)
        nonzero_sorted = [(tid, cnt) for tid, cnt in sorted_tokens if cnt > 0]
        if len(nonzero_sorted) > top_k:
            print(f"  │")
            print(f"  │ Bottom {bottom_k} least used (non-zero):")
            for tid, cnt in nonzero_sorted[-bottom_k:]:
                pct = cnt / total * 100
                print(f"  │   {tid:>5} {cnt:>8,} {pct:>6.2f}%")
        
        # Dead tokens (ID list, 축약)
        if s['dead'] > 0:
            dead_ids = [i for i in range(cb_size) if freq[i] == 0]
            print(f"  │")
            if len(dead_ids) <= 20:
                print(f"  │ Dead token IDs: {dead_ids}")
            else:
                print(f"  │ Dead token IDs: {dead_ids[:10]} ... {dead_ids[-5:]}")
        
        # Frequency distribution summary (how many tokens have X frequency)
        print(f"  │")
        print(f"  │ Frequency brackets:")
        brackets = [
            (0, 0, "= 0 (dead)"),
            (1, 10, "1-10"),
            (11, 100, "11-100"),
            (101, 1000, "101-1K"),
            (1001, 10000, "1K-10K"),
            (10001, 100000, "10K-100K"),
            (100001, float('inf'), "100K+"),
        ]
        for lo, hi, bname in brackets:
            if hi == float('inf'):
                cnt = np.sum(freq > lo - 1) if lo > 0 else 0
            elif lo == hi:
                cnt = np.sum(freq == lo)
            else:
                cnt = np.sum((freq >= lo) & (freq <= hi))
            if cnt > 0:
                bar_len = int(cnt / cb_size * 30)
                bar = "▓" * bar_len
                print(f"  │   {bname:>12}: {cnt:>4} tokens  {bar}")
        
        print(f"  └{'─'*50}┘")


def print_histogram(lengths, bins=10, width=40):
    """토큰 길이 히스토그램"""
    if len(lengths) == 0:
        return
    hist, edges = np.histogram(lengths, bins=bins)
    max_cnt = max(hist) if max(hist) > 0 else 1
    print(f"\n  Token Length Distribution:")
    for i in range(len(hist)):
        bar_len = int(hist[i] / max_cnt * width)
        bar = "█" * bar_len
        print(f"    {int(edges[i]):>4}-{int(edges[i+1]):>4} │ {hist[i]:>5} {bar}")


def save_distribution_plots(all_stats, output_dir):
    """
    토큰 분포 차트를 matplotlib으로 저장
    all_stats: {dataset: {split: stats_dict}}
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
    except ImportError:
        print("  [WARN] matplotlib not installed, skipping plots")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    for ds_name, splits in all_stats.items():
        for split, stats in splits.items():
            for part in ['body', 'lhand', 'rhand']:
                if part not in stats:
                    continue
                s = stats[part]
                freq = s['freq']
                cb_size = s['codebook_size']
                
                fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                fig.suptitle(f"{ds_name}/{split} — {part.upper()} "
                            f"(codebook={cb_size}, entropy={s['entropy']:.2f}bits, "
                            f"gini={s['gini']:.3f})", fontsize=13)
                
                # 1) Bar chart: frequency per token ID
                ax = axes[0]
                ax.bar(range(cb_size), freq, width=1.0, color='steelblue', alpha=0.8)
                ax.set_xlabel('Token ID')
                ax.set_ylabel('Frequency')
                ax.set_title(f'Token Frequency (used {s["unique"]}/{cb_size})')
                ax.set_xlim(-1, cb_size)
                
                # 2) Sorted frequency (rank plot)
                ax = axes[1]
                sorted_freq = np.sort(freq)[::-1]
                ax.bar(range(cb_size), sorted_freq, width=1.0, color='coral', alpha=0.8)
                ax.set_xlabel('Rank')
                ax.set_ylabel('Frequency')
                ax.set_title('Ranked Frequency (Zipf-like)')
                ax.set_xlim(-1, cb_size)
                
                # 3) Cumulative distribution
                ax = axes[2]
                cumsum = np.cumsum(sorted_freq) / sorted_freq.sum() * 100
                ax.plot(range(cb_size), cumsum, 'g-', linewidth=2)
                ax.axhline(y=80, color='r', linestyle='--', alpha=0.5, label='80%')
                ax.axhline(y=50, color='orange', linestyle='--', alpha=0.5, label='50%')
                # Mark how many tokens needed for 80%
                idx_80 = np.searchsorted(cumsum, 80)
                idx_50 = np.searchsorted(cumsum, 50)
                ax.axvline(x=idx_80, color='r', linestyle=':', alpha=0.5)
                ax.axvline(x=idx_50, color='orange', linestyle=':', alpha=0.5)
                ax.text(idx_80 + 1, 82, f'{idx_80} tokens', fontsize=9, color='red')
                ax.text(idx_50 + 1, 52, f'{idx_50} tokens', fontsize=9, color='orange')
                ax.set_xlabel('Number of tokens (ranked)')
                ax.set_ylabel('Cumulative % of total usage')
                ax.set_title('Cumulative Coverage')
                ax.legend(fontsize=9)
                ax.set_xlim(-1, cb_size)
                ax.set_ylim(0, 105)
                
                plt.tight_layout()
                fname = f"{ds_name}_{split}_{part}.png"
                plt.savefig(os.path.join(output_dir, fname), dpi=120, bbox_inches='tight')
                plt.close(fig)
    
    # Cross-dataset comparison (train split only)
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle("Token Distribution Comparison (train split)", fontsize=15, y=0.98)
    
    for col, part in enumerate(['body', 'lhand', 'rhand']):
        for row, ds_name in enumerate(['how2sign', 'csl', 'phoenix']):
            ax = axes[row][col]
            if ds_name in all_stats and 'train' in all_stats[ds_name]:
                s = all_stats[ds_name]['train'].get(part)
                if s:
                    freq = s['freq']
                    cb_size = s['codebook_size']
                    ax.bar(range(cb_size), freq, width=1.0, alpha=0.8)
                    ax.set_title(f"{ds_name} — {part} "
                                f"(ent={s['entropy']:.1f}, gini={s['gini']:.2f})",
                                fontsize=10)
                    ax.set_xlim(-1, cb_size)
                else:
                    ax.text(0.5, 0.5, 'N/A', ha='center', va='center')
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center')
            
            if row == 2:
                ax.set_xlabel('Token ID')
            if col == 0:
                ax.set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_train.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  Plots saved to: {output_dir}/")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Motion code 분포 분석 (train/val/test × how2sign/csl/phoenix)")
    parser.add_argument('--code_dir', type=str, required=True,
                        help='TOKENS 디렉토리 경로 (e.g., TOKENS_FSQ_h2s_csl_phoenix)')
    parser.add_argument('--h2s_root', type=str, default=None,
                        help='How2Sign 데이터 루트 (split별 매핑용)')
    parser.add_argument('--csl_root', type=str, default=None,
                        help='CSL-Daily 데이터 루트')
    parser.add_argument('--phoenix_root', type=str, default=None,
                        help='Phoenix_2014T 데이터 루트')
    parser.add_argument('--max_analyze', type=int, default=None,
                        help='분석할 최대 파일 수 (per split, 빠른 테스트용)')
    parser.add_argument('--output_json', type=str, default='auto',
                        help='결과 JSON 저장 경로 (default: auto=자동 이름, none=저장안함)')
    parser.add_argument('--plot_dir', type=str, default=None,
                        help='토큰 분포 차트 저장 디렉토리 (e.g., ./plots)')
    parser.add_argument('--top_k', type=int, default=15,
                        help='상위 N개 토큰 출력 (default: 15)')
    args = parser.parse_args()
    
    # Auto-generate JSON filename from code_dir
    if args.output_json == 'auto':
        dir_basename = os.path.basename(os.path.normpath(args.code_dir))
        args.output_json = f"code_stats_{dir_basename}.json"

    print("=" * 70)
    print("  Motion Code Distribution Analyzer")
    print("=" * 70)

    # ---- Step 1: Scan code files ----
    print(f"\n[1/3] Scanning code files: {args.code_dir}")
    dataset_files = scan_code_files(args.code_dir)
    
    for ds, files in dataset_files.items():
        print(f"  {ds}: {len(files)} .npy files")
    
    total_files = sum(len(f) for f in dataset_files.values())
    print(f"  Total: {total_files} files")

    # ---- Step 2: Load annotation name lists per split ----
    print(f"\n[2/3] Loading annotation name lists for split mapping...")
    
    split_name_map = {
        'how2sign': {},
        'csl': {},
        'phoenix': {},
    }
    
    if args.h2s_root and os.path.exists(args.h2s_root):
        try:
            import pandas as pd
            split_name_map['how2sign'] = load_h2s_names_by_split(args.h2s_root)
        except ImportError:
            print("  [WARN] pandas not installed, skipping H2S split mapping")
    else:
        print(f"  [INFO] H2S root not provided or not found, skip split mapping for how2sign")
    
    if args.csl_root and os.path.exists(args.csl_root):
        split_name_map['csl'] = load_csl_names_by_split(args.csl_root)
    else:
        print(f"  [INFO] CSL root not provided or not found, skip split mapping for csl")
    
    if args.phoenix_root and os.path.exists(args.phoenix_root):
        split_name_map['phoenix'] = load_phoenix_names_by_split(args.phoenix_root)
    else:
        print(f"  [INFO] Phoenix root not provided or not found, skip split mapping for phoenix")

    # ---- Step 3: Match & Analyze ----
    print(f"\n[3/3] Matching codes to splits & analyzing...")
    
    results = {}       # for JSON
    all_stats = {}     # for plots: {dataset: {split: stats}}
    
    for ds_name in ['how2sign', 'csl', 'phoenix']:
        if ds_name not in dataset_files or len(dataset_files[ds_name]) == 0:
            print(f"\n{'='*60}")
            print(f"  {ds_name.upper()}: No code files found, skipping")
            continue
        
        print(f"\n{'='*60}")
        print(f"  {ds_name.upper()}")
        print(f"{'='*60}")
        
        files = dataset_files[ds_name]  # [(name, path), ...]
        name_map = split_name_map.get(ds_name, {})
        
        # Classify each file into a split
        split_files = defaultdict(list)  # split -> [filepath, ...]
        split_counts = Counter()
        
        has_mapping = len(name_map) > 0
        
        for name, fpath in files:
            assigned = False
            if has_mapping:
                for split, name_set in name_map.items():
                    if name in name_set:
                        split_files[split].append(fpath)
                        split_counts[split] += 1
                        assigned = True
                        break
            
            if not assigned:
                split_files['unmatched'].append(fpath)
                split_counts['unmatched'] += 1
        
        # Print split distribution
        print_split_table(ds_name, split_counts, len(files))
        
        # Per-split code analysis
        ds_results = {}
        ds_stats = {}
        for split in ['train', 'val', 'test', 'unmatched']:
            if split not in split_files:
                continue
            
            fpaths = split_files[split]
            stats = analyze_codes(fpaths, max_samples=args.max_analyze)
            
            # 요약 출력
            print_code_stats(stats, label=f"{ds_name}/{split}")
            
            # 토큰 길이 히스토그램
            if len(stats['token_lengths']) > 0 and len(np.unique(stats['token_lengths'])) > 1:
                print_histogram(stats['token_lengths'])
            
            # 토큰 ID별 상세 분포 출력
            print_token_distribution(stats, label=f"{ds_name}/{split}", 
                                     top_k=args.top_k, bottom_k=5)
            
            ds_stats[split] = stats
            
            # Store for JSON — 전체 빈도 분포 포함
            tl = stats['token_lengths']
            ds_results[split] = {
                'num_files': stats['num_files'],
                'shapes': stats['shapes'],
                'token_lengths': {
                    'min': int(tl.min()) if len(tl) > 0 else None,
                    'max': int(tl.max()) if len(tl) > 0 else None,
                    'mean': float(tl.mean()) if len(tl) > 0 else None,
                    'std': float(tl.std()) if len(tl) > 0 else None,
                    'median': float(np.median(tl)) if len(tl) > 0 else None,
                    'distribution': dict(Counter(tl.tolist())) if len(tl) > 0 else {},
                },
            }
            for part in ['body', 'lhand', 'rhand']:
                if part not in stats:
                    continue
                s = stats[part]
                cb_size = s['codebook_size']
                ds_results[split][part] = {
                    'codebook_size': cb_size,
                    'unique_codes': s['unique'],
                    'dead_tokens': s['dead'],
                    'dead_token_ids': [int(i) for i in range(cb_size) if s['freq'][i] == 0],
                    'total_tokens': s['total_tokens'],
                    'entropy': s['entropy'],
                    'max_entropy': s['max_entropy'],
                    'entropy_ratio': s['entropy_ratio'],
                    'gini': s['gini'],
                    'top10pct_share': s['top10pct_share'],
                    # 전체 빈도 분포: {token_id: count}
                    'frequency': {int(tid): int(cnt) for tid, cnt in enumerate(s['freq']) if cnt > 0},
                    # 정렬된 랭킹: [[token_id, count], ...]
                    'ranked': [[int(tid), int(cnt)] for tid, cnt in 
                               sorted(s['counter'].items(), key=lambda x: -x[1])],
                }
        
        results[ds_name] = ds_results
        all_stats[ds_name] = ds_stats

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"  SUMMARY: FILE COUNTS")
    print(f"{'='*70}")
    print(f"\n  {'Dataset':<12} {'train':>8} {'val':>8} {'test':>8} {'unmatch':>8} {'total':>8}")
    print(f"  {'-'*52}")
    grand_total = 0
    for ds_name in ['how2sign', 'csl', 'phoenix']:
        if ds_name not in dataset_files:
            continue
        files = dataset_files[ds_name]
        name_map = split_name_map.get(ds_name, {})
        
        counts = {}
        for name, _ in files:
            assigned = False
            for split, name_set in name_map.items():
                if name in name_set:
                    counts[split] = counts.get(split, 0) + 1
                    assigned = True
                    break
            if not assigned:
                counts['unmatched'] = counts.get('unmatched', 0) + 1
        
        tr = counts.get('train', 0)
        va = counts.get('val', 0)
        te = counts.get('test', 0)
        un = counts.get('unmatched', 0)
        tot = sum(counts.values())
        grand_total += tot
        print(f"  {ds_name:<12} {tr:>8,} {va:>8,} {te:>8,} {un:>8,} {tot:>8,}")
    
    print(f"  {'-'*52}")
    print(f"  {'TOTAL':<12} {'':>8} {'':>8} {'':>8} {'':>8} {grand_total:>8,}")
    
    # ---- Cross-dataset token quality comparison (train only) ----
    print(f"\n{'='*70}")
    print(f"  SUMMARY: TOKEN DISTRIBUTION QUALITY (train split)")
    print(f"{'='*70}")
    print(f"\n  {'Dataset':<10} {'Part':<6} {'CB':>4} {'Used':>5} {'Dead':>5} "
          f"{'Entropy':>8} {'MaxEnt':>8} {'Ent%':>6} {'Gini':>6} {'Top10%→':>8}")
    print(f"  {'-'*78}")
    
    for ds_name in ['how2sign', 'csl', 'phoenix']:
        if ds_name not in all_stats:
            continue
        # Use train if available, else first available split
        split = 'train' if 'train' in all_stats[ds_name] else list(all_stats[ds_name].keys())[0]
        stats = all_stats[ds_name][split]
        for part in ['body', 'lhand', 'rhand']:
            if part not in stats:
                continue
            s = stats[part]
            print(f"  {ds_name:<10} {part:<6} {s['codebook_size']:>4} {s['unique']:>5} {s['dead']:>5} "
                  f"{s['entropy']:>8.2f} {s['max_entropy']:>8.2f} {s['entropy_ratio']*100:>5.1f}% "
                  f"{s['gini']:>6.3f} {s['top10pct_share']:>7.1f}%")
        print(f"  {'-'*78}")
    
    # ---- Save plots ----
    if args.plot_dir:
        print(f"\n[+] Saving distribution plots...")
        save_distribution_plots(all_stats, args.plot_dir)
    
    # ---- Save JSON ----
    if args.output_json and args.output_json.lower() != 'none':
        # Add summary to JSON
        summary = {
            'file_counts': {},
            'token_quality': {},
        }
        for ds_name in ['how2sign', 'csl', 'phoenix']:
            if ds_name not in dataset_files:
                continue
            files = dataset_files[ds_name]
            name_map = split_name_map.get(ds_name, {})
            counts = {}
            for name, _ in files:
                assigned = False
                for split, name_set in name_map.items():
                    if name in name_set:
                        counts[split] = counts.get(split, 0) + 1
                        assigned = True
                        break
                if not assigned:
                    counts['unmatched'] = counts.get('unmatched', 0) + 1
            summary['file_counts'][ds_name] = counts
            
            # Token quality from train (or first available)
            if ds_name in all_stats:
                sp = 'train' if 'train' in all_stats[ds_name] else list(all_stats[ds_name].keys())[0]
                st = all_stats[ds_name][sp]
                tq = {}
                for part in ['body', 'lhand', 'rhand']:
                    if part in st:
                        s = st[part]
                        tq[part] = {
                            'codebook_size': s['codebook_size'],
                            'used': s['unique'],
                            'dead': s['dead'],
                            'entropy': s['entropy'],
                            'max_entropy': s['max_entropy'],
                            'entropy_ratio': s['entropy_ratio'],
                            'gini': s['gini'],
                            'top10pct_share': s['top10pct_share'],
                        }
                summary['token_quality'][ds_name] = tq
        
        json_out = {
            'summary': summary,
            'datasets': results,
        }
        
        with open(args.output_json, 'w') as f:
            json.dump(json_out, f, indent=2, default=str)
        print(f"\n  JSON saved to: {args.output_json}")
    
    print()


if __name__ == "__main__":
    main()