"""
precompute_text_features.py — Pre-compute mBart encoder features

Run once, saves text features for all splits.
Training then loads these instead of running encoder every batch → 2~3x faster.

Usage:
    python precompute_text_features.py \
        --model_path deps/mbart-h2s-csl-phoenix \
        --data_root ./data/How2Sign \
        --csl_root ./data/CSL-Daily \
        --phoenix_root ./data/Phoenix_2014T \
        --device cuda:0

Output:
    {data_root}/TEXT_FEATURES_mbart/train.pt
    {data_root}/TEXT_FEATURES_mbart/val.pt
    {data_root}/TEXT_FEATURES_mbart/test.pt

    Each file: dict { name: {'hidden': (S, 1024) fp16, 'mask': (S,) bool, 'src': str} }
"""

import os, argparse, gzip, pickle
import torch
import pandas as pd
from tqdm import tqdm
from transformers import MBartTokenizer, MBartModel

_orig_load = torch.load
def _patched_load(*a, **kw):
    kw.setdefault('weights_only', False)
    return _orig_load(*a, **kw)
torch.load = _patched_load

BAD_IDS = set([
    '0DU7wWLK-QU_0-8-rgb_front','0ICZi26jdaQ_28-5-rgb_front','0vNfEYst_tQ_11-8-rgb_front',
    '13X0vEMNm7M_8-5-rgb_front','14weIYQswlE_23-8-rgb_front','1B56XMJ-j1Q_13-8-rgb_front',
    '1P0oKY4FNyI_0-8-rgb_front','1dpRaxOTfZs_0-8-rgb_front','1ei1kVTw23A_29-8-rgb_front',
    '1spCnuBmWYk_0-8-rgb_front','2-vXO7MMLJc_0-5-rgb_front','21PbS6wnHtY_0-5-rgb_front',
    '3tyfxL2wO-M_0-8-rgb_front','BpYDl3AO4B8_0-1-rgb_front','CH7AviIr0-0_14-8-rgb_front',
    'CJ8RyW9pzKU_6-8-rgb_front','D0T7ho08Q3o_25-2-rgb_front','Db5SUQvNsHc_18-1-rgb_front',
    'Eh697LCFjTw_0-3-rgb_front','F-p1IdedNbg_23-8-rgb_front','aUBQCNegrYc_13-1-rgb_front',
    'cvn7htBA8Xc_9-8-rgb_front','czBrBQgZIuc_19-5-rgb_front','dbSAB8F8GYc_11-9-rgb_front',
    'doMosV-zfCI_7-2-rgb_front','dvBdWGLzayI_10-8-rgb_front','eBrlZcccILg_26-3-rgb_front',
    '39FN42e41r0_17-1-rgb_front','a4Nxq0QV_WA_9-3-rgb_front','fzrJBu2qsM8_11-8-rgb_front',
    'g3Cc_1-V31U_12-3-rgb_front',
])

SRC_TO_LANG = {'how2sign': 'en_XX', 'csl': 'zh_CN', 'phoenix': 'de_DE'}


def load_annotations(data_root, csl_root, phoenix_root, split):
    samples = []

    # How2Sign
    csv_path = os.path.join(data_root, split, 're_aligned',
                            f'how2sign_realigned_{split}_preprocessed_fps.csv')
    if os.path.exists(csv_path):
        csv = pd.read_csv(csv_path)
        csv['DURATION'] = csv['END_REALIGNED'] - csv['START_REALIGNED']
        csv = csv[csv['DURATION'] < 30].reset_index(drop=True)
        for _, row in csv.iterrows():
            name = row['SENTENCE_NAME']
            if name not in BAD_IDS:
                samples.append({'name': name, 'text': str(row['SENTENCE']), 'src': 'how2sign'})

    # CSL
    ann_name = 'csl_clean.train' if split == 'train' else f'csl_clean.{split}'
    ann_path = os.path.join(csl_root, ann_name)
    if os.path.exists(ann_path):
        with gzip.open(ann_path, 'rb') as f:
            for item in pickle.load(f):
                samples.append({'name': item['name'], 'text': str(item['text']), 'src': 'csl'})

    # Phoenix
    phn = 'phoenix14t.dev' if split == 'val' else f'phoenix14t.{split}'
    ann_path = os.path.join(phoenix_root, phn)
    if os.path.exists(ann_path):
        with gzip.open(ann_path, 'rb') as f:
            for item in pickle.load(f):
                samples.append({'name': item['name'], 'text': str(item['text']), 'src': 'phoenix'})

    return samples


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default='deps/mbart-h2s-csl-phoenix')
    parser.add_argument('--data_root', default='./data/How2Sign')
    parser.add_argument('--csl_root', default='./data/CSL-Daily')
    parser.add_argument('--phoenix_root', default='./data/Phoenix_2014T')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    output_dir = os.path.join(args.data_root, 'TEXT_FEATURES_mbart')
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading mBart from {args.model_path}...")
    tokenizer = MBartTokenizer.from_pretrained(args.model_path, legacy=True)
    tokenizer.add_tokens(['en_ASL', 'zh_CSL', 'de_DGS'], special_tokens=True)
    mbart = MBartModel.from_pretrained(args.model_path)
    mbart.resize_token_embeddings(len(tokenizer))
    encoder = mbart.get_encoder().eval().to(device)
    del mbart
    torch.cuda.empty_cache()
    print(f"  Encoder loaded on {device}")

    for split in ['train', 'val', 'test']:
        out_path = os.path.join(output_dir, f'{split}.pt')
        if os.path.exists(out_path):
            print(f"[{split}] already exists, skip")
            continue

        samples = load_annotations(args.data_root, args.csl_root, args.phoenix_root, split)
        print(f"\n[{split}] {len(samples)} samples")

        features = {}
        for s in tqdm(samples, desc=split):
            lang = SRC_TO_LANG.get(s['src'], 'en_XX')
            lang_id = tokenizer.convert_tokens_to_ids(lang)

            enc = tokenizer([s['text']], padding=False, truncation=True,
                            max_length=128, return_tensors='pt').to(device)

            # Set language token
            input_ids = enc['input_ids']
            token_len = enc['attention_mask'].sum().item()
            input_ids[0, token_len - 1] = lang_id

            out = encoder(input_ids=input_ids, attention_mask=enc['attention_mask'])

            features[s['name']] = {
                'hidden': out.last_hidden_state[0].cpu().half(),  # (S, 1024) fp16
                'mask': enc['attention_mask'][0].cpu().bool(),     # (S,)
                'src': s['src'],
            }

        torch.save(features, out_path)
        total_tok = sum(v['hidden'].shape[0] for v in features.values())
        print(f"  Saved {len(features)} samples, {total_tok} total tokens, "
              f"~{total_tok * 1024 * 2 / 1024 / 1024:.0f} MB")

    print("\nDone!")


if __name__ == "__main__":
    main()
