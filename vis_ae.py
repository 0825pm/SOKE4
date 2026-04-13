"""
vis_ae.py — HoT-QFormer AE Visualization

Usage:
    python vis_ae.py \
        --checkpoint experiments/mgpt/HoT_QFormer_AE/checkpoints/last.ckpt \
        --cfg configs/hot_qformer_ae.yaml \
        --output vis_ae --splits val --datasets how2sign,csl,phoenix \
        --num_samples 3 --gpu 0
"""
import os, sys, argparse, json, numpy as np, torch, pytorch_lightning as pl
from tqdm import tqdm

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--checkpoint', type=str, required=True)
parser.add_argument('--output', type=str, default='vis_ae')
parser.add_argument('--num_samples', type=int, default=3)
parser.add_argument('--splits', type=str, default='val')
parser.add_argument('--datasets', type=str, default='how2sign,csl,phoenix')
parser.add_argument('--fps', type=int, default=25)
parser.add_argument('--no_video', action='store_true')
parser.add_argument('--gpu', type=int, default=0)
custom_args, remaining = parser.parse_known_args()
os.environ['CUDA_VISIBLE_DEVICES'] = str(custom_args.gpu)
sys.argv = [sys.argv[0]] + remaining

import matplotlib; matplotlib.use('Agg')
import warnings; warnings.filterwarnings("ignore", "Glyph")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mGPT.config import parse_args
from mGPT.data.build_data import build_data
from hot_qformer_ae import HoTQFormerAutoEncoder
from lightning_module_ae import HoTQFormerLitModule

# ─── Skeleton helpers ─────────────────────────────────────
def get_connections(J):
    upper = [(12,15),(12,13),(13,16),(16,18),(18,20),(12,14),(14,17),(17,19),(19,21)]
    hl, hr = [], []
    if J >= 55:
        for f in range(5): b=25+f*3; hl+=[(20,b),(b,b+1),(b+1,b+2)]
        for f in range(5): b=40+f*3; hr+=[(21,b),(b,b+1),(b+1,b+2)]
    return [(i,j) for i,j in upper+hl+hr if i<J and j<J]

def root_center(j, r=12):
    return j - j[:,r:r+1] if j.ndim==3 else j - j[r:r+1]

@torch.no_grad()
def feats2joints(feat, mean, std, dev):
    from mGPT.utils.human_models import get_coord
    feat = feat * std.to(dev) + mean.to(dev)
    B, T = feat.shape[:2]
    z = torch.zeros(B, T, 36, device=dev)
    sp = torch.tensor([[-0.07284723,0.1795129,-0.27608207,0.135155,0.10748172,
        0.16037364,-0.01616933,-0.03450319,0.01369138,0.01108842]]).to(dev).expand(B*T,-1)
    f = torch.cat([z, feat], -1).view(B*T, -1)
    _, joints = get_coord(root_pose=f[...,:3], body_pose=f[...,3:66], lhand_pose=f[...,66:111],
                          rhand_pose=f[...,111:156], jaw_pose=f[...,156:159], shape=sp, expr=f[...,159:169])
    return joints.view(B, T, -1, 3)

def save_video(gt, gen, path, title='', fps=25):
    T = min(len(gt), len(gen)); J = gt.shape[1]
    seqs = [root_center(s[:T].copy()) for s in [gt, gen]]
    conns = get_connections(J)
    cols = {'b': '#2196F3', 'l': '#F44336', 'r': '#4CAF50'}
    valid = [12,13,14,15,16,17,18,19,20,21]+list(range(25,min(55,J)))
    allv = np.concatenate([s[:,valid] for s in seqs])
    vx,vy = allv[:,:,0].flatten(), allv[:,:,1].flatten()
    mx = max(vx.max()-vx.min(), vy.max()-vy.min())*1.3; mx = max(mx, 0.01)
    cx, cy = (vx.max()+vx.min())/2, (vy.max()+vy.min())/2
    fig, axes = plt.subplots(1,2,figsize=(12,6))
    if title: fig.suptitle(title, fontsize=10)
    elems = []
    for ax, lab in zip(axes, ['Ground Truth', 'Reconstructed']):
        ax.set_xlim(cx-mx/2,cx+mx/2); ax.set_ylim(cy-mx/2,cy+mx/2)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title(lab, fontweight='bold')
        lines = []
        for i,j in conns:
            c = cols['r'] if (i>=40 or j>=40) else cols['l'] if (i>=25 or j>=25) else cols['b']
            ln, = ax.plot([],[],color=c,linewidth=1.0 if(i>=25 or j>=25)else 1.5,alpha=0.8)
            lines.append((ln,i,j))
        ub = [i for i in [12,13,14,15,16,17,18,19,20,21] if i<J]
        elems.append((lines,ax.scatter([],[],c=cols['b'],s=10,zorder=5),
                       ax.scatter([],[],c=cols['l'],s=5,zorder=5),
                       ax.scatter([],[],c=cols['r'],s=5,zorder=5),ub))
    plt.tight_layout()
    def update(fr):
        for seq,(lines,sb,sl,sr,ub) in zip(seqs,elems):
            fd=seq[min(fr,len(seq)-1)]; x,y=fd[:,0],fd[:,1]
            for ln,i,j in lines: ln.set_data([x[i],x[j]],[y[i],y[j]])
            sb.set_offsets(np.c_[x[ub],y[ub]])
            if J>25: sl.set_offsets(np.c_[x[25:40],y[25:40]])
            if J>40: sr.set_offsets(np.c_[x[40:55],y[40:55]])
        return []
    anim = FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=False)
    try: anim.save(path, writer=FFMpegWriter(fps=fps, bitrate=2000))
    except: anim.save(path.replace('.mp4','.gif'), writer='pillow', fps=min(fps,10))
    plt.close(fig)

def norm_src(s):
    s = (s or 'unknown').lower()
    if 'how2sign' in s or 'h2s' in s: return 'how2sign'
    elif 'csl' in s: return 'csl'
    elif 'phoenix' in s: return 'phoenix'
    return s

# ─── Main ─────────────────────────────────────────────────
def main():
    cfg = parse_args(phase="test"); cfg.TRAIN.STAGE = "vae"
    pl.seed_everything(1234)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    splits = [s.strip() for s in custom_args.splits.split(',')]
    datasets = [d.strip().lower() for d in custom_args.datasets.split(',')]
    os.makedirs(custom_args.output, exist_ok=True)

    print(f"\n{'='*60}\n  HoT-QFormer AE Visualization\n{'='*60}")

    # Load model — manual load (bypass weights_only issue)
    model = HoTQFormerLitModule(cfg=cfg, datamodule=None)
    sd = torch.load(custom_args.checkpoint, map_location=device, weights_only=False)['state_dict']
    model.load_state_dict(sd, strict=False); del sd
    model.eval().to(device)
    ae = model.autoencoder
    print(f"  Params: {sum(p.numel() for p in ae.parameters()):,}")

    # Mean/std
    mean = torch.load(cfg.DATASET.H2S.MEAN_PATH, map_location=device)
    std = torch.load(cfg.DATASET.H2S.STD_PATH, map_location=device)
    mean = mean[(3+3*11):]; mean = torch.cat([mean[:-20], mean[-10:]])
    std = std[(3+3*11):]; std = torch.cat([std[:-20], std[-10:]])

    has_f2j = False
    try: feats2joints(torch.zeros(1,4,133,device=device), mean, std, device); has_f2j = True; print("  feats2joints: OK")
    except Exception as e: print(f"  feats2joints: N/A ({e})")

    # Data
    dm = build_data(cfg); dm.setup('fit')
    all_metrics = []

    for split in splits:
        print(f"\n{'='*60}\n  {split.upper()}\n{'='*60}")
        loader = dm.val_dataloader() if split == 'val' else dm.train_dataloader()
        collected = {ds: 0 for ds in datasets}

        for batch in tqdm(loader, desc=split):
            if all(collected[ds] >= custom_args.num_samples for ds in datasets): break
            motion = batch['motion'].to(device)
            lengths, srcs, texts = batch['length'], batch.get('src', ['']*motion.shape[0]), batch.get('text', ['']*motion.shape[0])

            for i in range(motion.shape[0]):
                ds = norm_src(srcs[i])
                if ds not in datasets or collected[ds] >= custom_args.num_samples: continue
                L = lengths[i] if isinstance(lengths[i], int) else lengths[i].item()
                m_in = motion[i:i+1, :L]

                with torch.no_grad():
                    latent = ae.encode(m_in)  # single tensor
                    recon = ae.decode(latent, L)

                gt_np, rec_np = m_in[0].cpu().numpy(), recon[0].cpu().numpy()
                rmse = float(np.sqrt(((gt_np-rec_np)**2).mean()))
                met = {'name': batch.get('name',[''])[i], 'src': ds, 'split': split,
                       'length': L, 'feat_rmse': rmse, 'text': texts[i] if i<len(texts) else ''}

                if has_f2j:
                    try:
                        gtj = feats2joints(m_in, mean, std, device)[0].cpu().numpy()*2.0
                        recj = feats2joints(recon, mean, std, device)[0].cpu().numpy()*2.0
                        d = np.sqrt(((gtj-recj)**2).sum(-1))
                        met['mpjpe'] = float(d.mean())
                    except: pass

                all_metrics.append(met)
                print(f"  [{ds}] {met['name']} L={L} rmse={rmse:.4f}", end='')
                if 'mpjpe' in met: print(f" mpjpe={met['mpjpe']:.4f}", end='')
                print()

                if has_f2j and not custom_args.no_video:
                    try:
                        od = os.path.join(custom_args.output, split, ds); os.makedirs(od, exist_ok=True)
                        vp = os.path.join(od, f"{collected[ds]:03d}_{str(met['name']).replace('/', '_')}.mp4")
                        save_video(gtj, recj, vp, f"{ds}: {texts[i][:50]}", custom_args.fps)
                    except Exception as e: print(f"    Video err: {e}")
                collected[ds] += 1

    # Summary
    print(f"\n{'='*60}\n  Summary ({len(all_metrics)} samples)\n{'='*60}")
    if all_metrics:
        print(f"  rmse: {np.mean([m['feat_rmse'] for m in all_metrics]):.4f}")
        mp = [m['mpjpe'] for m in all_metrics if 'mpjpe' in m]
        if mp: print(f"  MPJPE: {np.mean(mp):.4f}")
    with open(os.path.join(custom_args.output, 'metrics.json'), 'w') as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

if __name__ == "__main__": main()
