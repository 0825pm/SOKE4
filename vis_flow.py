"""
vis_flow.py — TextPoseFlow Visualization (4 sampling strategies)

Usage:
    python vis_flow.py \
        --flow_ckpt experiments/mgpt/RectifiedFlow_v1/checkpoints/last-v1.ckpt \
        --ae_ckpt experiments/mgpt/HoT_QFormer_AE/checkpoints/last.ckpt \
        --output vis_flow --num_samples 5 --gpu 0
"""
import os, sys, argparse, json, time, numpy as np, torch
from tqdm import tqdm
from collections import defaultdict

_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, 'weights_only': kw.get('weights_only', False)})
torch.backends.cudnn.enabled = False
torch.set_float32_matmul_precision('medium')

parser = argparse.ArgumentParser()
parser.add_argument('--flow_ckpt', type=str, required=True)
parser.add_argument('--ae_ckpt', type=str, required=True)
parser.add_argument('--text_cache', type=str, default='/home/user/Projects/research/LG-Tok/data/text_features_mbart.pt')
parser.add_argument('--pose_cache', type=str, default='/home/user/Projects/research/LG-Tok/data/pose_latents_val.pt')
parser.add_argument('--data_root', type=str, default='/home/user/Projects/research/LG-Tok/data')
parser.add_argument('--output', type=str, default='vis_flow')
parser.add_argument('--num_samples', type=int, default=5)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--fps', type=int, default=25)
parser.add_argument('--no_video', action='store_true')
args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(args.output, exist_ok=True)

import matplotlib; matplotlib.use('Agg')
import warnings; warnings.filterwarnings("ignore", "Glyph")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


# =============================================================================
# Skeleton helpers (from vis_ae.py)
# =============================================================================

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

def save_video(gt, gen_dict, path, title='', fps=25):
    """GT + multiple generated sequences side by side. gen_dict = {name: joints_np}"""
    n_panels = 1 + len(gen_dict)
    gen_names = list(gen_dict.keys())
    gen_seqs = [gen_dict[k] for k in gen_names]
    all_seqs_raw = [gt] + gen_seqs
    T = min(s.shape[0] for s in all_seqs_raw)
    J = gt.shape[1]

    seqs = [root_center(s[:T].copy()) for s in all_seqs_raw]
    conns = get_connections(J)
    cols = {'b': '#2196F3', 'l': '#F44336', 'r': '#4CAF50'}
    valid = [12,13,14,15,16,17,18,19,20,21]+list(range(25,min(55,J)))

    allv = np.concatenate([s[:,valid] for s in seqs])
    vx, vy = allv[:,:,0].flatten(), allv[:,:,1].flatten()
    mx = max(vx.max()-vx.min(), vy.max()-vy.min())*1.3; mx = max(mx, 0.01)
    cx, cy = (vx.max()+vx.min())/2, (vy.max()+vy.min())/2

    fig, axes = plt.subplots(1, n_panels, figsize=(5*n_panels, 6))
    if n_panels == 1: axes = [axes]
    if title: fig.suptitle(title, fontsize=9, y=0.98)

    panel_labels = ['Ground Truth'] + gen_names
    elems = []
    for ax, lab in zip(axes, panel_labels):
        ax.set_xlim(cx-mx/2, cx+mx/2); ax.set_ylim(cy-mx/2, cy+mx/2)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title(lab, fontsize=9, fontweight='bold')
        lines = []
        for i,j in conns:
            c = cols['r'] if (i>=40 or j>=40) else cols['l'] if (i>=25 or j>=25) else cols['b']
            ln, = ax.plot([],[],color=c,linewidth=1.0 if(i>=25 or j>=25) else 1.5, alpha=0.8)
            lines.append((ln,i,j))
        ub = [i for i in [12,13,14,15,16,17,18,19,20,21] if i<J]
        elems.append((lines,
                      ax.scatter([],[],c=cols['b'],s=10,zorder=5),
                      ax.scatter([],[],c=cols['l'],s=5,zorder=5),
                      ax.scatter([],[],c=cols['r'],s=5,zorder=5), ub))
    plt.tight_layout()

    def update(fr):
        for seq,(lines,sb,sl,sr,ub) in zip(seqs,elems):
            fd = seq[min(fr,len(seq)-1)]; x,y = fd[:,0], fd[:,1]
            for ln,i,j in lines: ln.set_data([x[i],x[j]], [y[i],y[j]])
            sb.set_offsets(np.c_[x[ub],y[ub]])
            if J>25: sl.set_offsets(np.c_[x[25:40],y[25:40]])
            if J>40: sr.set_offsets(np.c_[x[40:55],y[40:55]])
        return []

    anim = FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=False)
    try: anim.save(path, writer=FFMpegWriter(fps=fps, bitrate=2000))
    except: anim.save(path.replace('.mp4','.gif'), writer='pillow', fps=min(fps,10))
    plt.close(fig)


# =============================================================================
# Load models
# =============================================================================

print(f"\n{'='*60}\n  TextPoseFlow Visualization\n{'='*60}")

print("\n[1/4] Loading models...")
from flow_lightning import FlowLitModule
from hot_qformer_ae_cl import HoTQFormerAE_CL

# Flow
lit = FlowLitModule.load_from_checkpoint(args.flow_ckpt, cfg=None, map_location=device)
flow = lit.model.eval().to(device)
n = sum(p.numel() for p in flow.parameters())
print(f"  Flow: {n:,} params ({n/1e6:.1f}M)")

# AE decoder
ae = HoTQFormerAE_CL(motion_dim=133, embed_dim=256, num_queries=32)
ckpt = torch.load(args.ae_ckpt, map_location='cpu')
sd = ckpt.get('state_dict', ckpt)
cleaned = {}
for k, v in sd.items():
    new_key = k.replace('autoencoder.', '')
    if new_key.endswith('_transformer.pos_embed'):
        new_key = new_key.replace('.pos_embed', '.temporal_pos_embed')
    cleaned[new_key] = v
ae.load_state_dict(cleaned, strict=False)
ae.eval().to(device)
for p in ae.parameters(): p.requires_grad = False
print(f"  AE decoder loaded.")

# Mean/std
csl_root = os.path.join(args.data_root, 'CSL-Daily')
mean = torch.load(os.path.join(csl_root, 'mean.pt'), map_location=device)
std = torch.load(os.path.join(csl_root, 'std.pt'), map_location=device)
mean = mean[(3+3*11):]; mean = torch.cat([mean[:-20], mean[-10:]])
std = std[(3+3*11):]; std = torch.cat([std[:-20], std[-10:]])

# feats2joints check
has_f2j = False
try:
    feats2joints(torch.zeros(1,4,133,device=device), mean, std, device)
    has_f2j = True; print("  feats2joints: OK")
except Exception as e:
    print(f"  feats2joints: N/A ({e}), using pseudo-joints")


# =============================================================================
# Load data
# =============================================================================

print("\n[2/4] Loading precomputed features...")
text_cache = torch.load(args.text_cache, map_location='cpu')
pose_cache = torch.load(args.pose_cache, map_location='cpu')
common = sorted(set(text_cache) & set(pose_cache))
samples = common[:args.num_samples]
print(f"  {len(common)} available, using {len(samples)}")


# =============================================================================
# Sampling strategies
# =============================================================================

STRATEGIES = {
    'det_10':     dict(method='sample',         num_steps=10, cfg_scale=1.0),
    'cfg_10':     dict(method='sample',         num_steps=10, cfg_scale=2.5),
    'diverse_10': dict(method='sample_diverse', num_steps=10, cfg_scale=1.0, noise_scale=0.3),
    'det_1':      dict(method='sample',         num_steps=1,  cfg_scale=1.0),
    'det_2':      dict(method='sample',         num_steps=2,  cfg_scale=1.0),
    'det_4':      dict(method='sample',         num_steps=4,  cfg_scale=1.0),
}


@torch.no_grad()
def generate(flow_model, ae_model, text_feat, text_mask, target_length, strategy):
    """Generate motion with timing."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if strategy['method'] == 'sample_diverse':
        latent = flow_model.sample_diverse(
            text_feat, text_mask,
            num_steps=strategy['num_steps'],
            cfg_scale=strategy['cfg_scale'],
            noise_scale=strategy.get('noise_scale', 0.3))
    else:
        latent = flow_model.sample(
            text_feat, text_mask,
            num_steps=strategy['num_steps'],
            cfg_scale=strategy['cfg_scale'])

    torch.cuda.synchronize()
    t_flow = time.perf_counter() - t0

    t1 = time.perf_counter()
    motion = ae_model.decode(latent, target_length)
    torch.cuda.synchronize()
    t_decode = time.perf_counter() - t1

    return motion, latent, t_flow, t_decode


def compute_metrics(gt_feats, gen_feats):
    m = {}
    m['l1'] = float(np.abs(gt_feats - gen_feats).mean())
    m['rmse'] = float(np.sqrt(((gt_feats - gen_feats)**2).mean()))
    D = gt_feats.shape[-1]
    if D == 133:
        m['rmse_body']  = float(np.sqrt(((gt_feats[:,:30]-gen_feats[:,:30])**2).mean()))
        m['rmse_lhand'] = float(np.sqrt(((gt_feats[:,30:75]-gen_feats[:,30:75])**2).mean()))
        m['rmse_rhand'] = float(np.sqrt(((gt_feats[:,75:120]-gen_feats[:,75:120])**2).mean()))
    gt_vel = np.diff(gt_feats, axis=0)
    gen_vel = np.diff(gen_feats, axis=0)
    m['vel_error'] = float(np.abs(gt_vel - gen_vel).mean())
    return m


def get_joints(motion_tensor, length):
    """Convert motion features to joints for rendering."""
    feat = motion_tensor[:, :length]
    if has_f2j:
        joints = feats2joints(feat, mean, std, device)[0].cpu().numpy() * 2.0
    else:
        feat_denorm = (feat[0] * std + mean).cpu().numpy()
        n_j = feat_denorm.shape[-1] // 3
        joints = feat_denorm[:, :n_j*3].reshape(-1, n_j, 3)
    return joints


def norm_src(s):
    s = (s or 'unknown').lower()
    if 'how2sign' in s or 'h2s' in s: return 'how2sign'
    elif 'csl' in s: return 'csl'
    elif 'phoenix' in s: return 'phoenix'
    return s


# =============================================================================
# Main loop
# =============================================================================

print(f"\n[3/4] Generating {len(samples)} samples × {len(STRATEGIES)} strategies...")

all_results = []
timing = defaultdict(list)

for idx, name in enumerate(tqdm(samples, desc="Samples")):
    text_feat = text_cache[name].float().unsqueeze(0).to(device)
    text_mask = torch.ones(1, text_feat.shape[1], dtype=torch.bool, device=device)
    pose_entry = pose_cache[name]
    gt_latent = pose_entry['latent'].float().unsqueeze(0).to(device)
    target_length = pose_entry['length']
    src = norm_src(pose_entry.get('src', 'unknown'))

    # GT motion from latent
    gt_motion = ae.decode(gt_latent, target_length)
    gt_feats = (gt_motion[0, :target_length] * std + mean).cpu().numpy() if not has_f2j \
               else gt_motion[0, :target_length].cpu().numpy()  # raw for metrics
    gt_feats_raw = gt_motion[0, :target_length].cpu().numpy()
    gt_joints = get_joints(gt_motion, target_length)

    gen_joints_dict = {}
    result = {'name': name, 'src': src, 'length': target_length, 'strategies': {}}

    for sname, scfg in STRATEGIES.items():
        gen_motion, gen_latent, t_flow, t_decode = generate(flow, ae, text_feat, text_mask, target_length, scfg)

        gen_feats_raw = gen_motion[0, :target_length].cpu().numpy()
        metrics = compute_metrics(gt_feats_raw, gen_feats_raw)
        metrics['time_flow_ms'] = t_flow * 1000
        metrics['time_decode_ms'] = t_decode * 1000
        metrics['time_total_ms'] = (t_flow + t_decode) * 1000
        metrics['latent_mse'] = float(((gen_latent - gt_latent)**2).mean().item())

        # MPJPE if joints available
        gen_joints = get_joints(gen_motion, target_length)
        if has_f2j:
            d = np.sqrt(((gt_joints - gen_joints)**2).sum(-1))
            metrics['mpjpe'] = float(d.mean())

        result['strategies'][sname] = metrics
        timing[sname].append((t_flow + t_decode) * 1000)
        gen_joints_dict[sname] = gen_joints

        if idx == 0:
            print(f"  [{sname}] RMSE={metrics['rmse']:.4f}, "
                  f"time={metrics['time_total_ms']:.1f}ms", end='')
            if 'mpjpe' in metrics: print(f", MPJPE={metrics['mpjpe']:.4f}", end='')
            print()

    all_results.append(result)

    # Video: GT + 3 main strategies
    if not args.no_video:
        video_strats = {k: gen_joints_dict[k] for k in ['det_10', 'cfg_10', 'diverse_10'] if k in gen_joints_dict}
        od = os.path.join(args.output, src); os.makedirs(od, exist_ok=True)
        safe_name = str(name).replace('/', '_')
        vp = os.path.join(od, f"{idx:03d}_{safe_name}.mp4")
        save_video(gt_joints, video_strats, vp, f"{src}: {name[:60]}", args.fps)


# =============================================================================
# Summary
# =============================================================================

print(f"\n{'='*60}")
print(f"[4/4] Summary ({len(samples)} samples)")
print(f"{'='*60}")

header = f"{'Strategy':<12} {'RMSE':>7} {'Body':>7} {'LHand':>7} {'RHand':>7} {'Vel':>7}"
if has_f2j: header += f" {'MPJPE':>7}"
header += f" {'ms':>8}"
print(f"\n{header}")
print("-" * len(header))

for sname in STRATEGIES:
    rs = [r['strategies'][sname] for r in all_results]
    row = f"{sname:<12} {np.mean([r['rmse'] for r in rs]):7.4f} " \
          f"{np.mean([r.get('rmse_body',0) for r in rs]):7.4f} " \
          f"{np.mean([r.get('rmse_lhand',0) for r in rs]):7.4f} " \
          f"{np.mean([r.get('rmse_rhand',0) for r in rs]):7.4f} " \
          f"{np.mean([r['vel_error'] for r in rs]):7.4f}"
    if has_f2j:
        row += f" {np.mean([r.get('mpjpe',0) for r in rs]):7.4f}"
    row += f" {np.mean(timing[sname]):8.1f}"
    print(row)

# Speed comparison
print(f"\nSpeed comparison:")
d10 = np.mean(timing['det_10'])
print(f"  Ours (10-step):  {d10:.1f}ms")
print(f"  Ours (4-step):   {np.mean(timing['det_4']):.1f}ms")
print(f"  Ours (1-step):   {np.mean(timing['det_1']):.1f}ms")
print(f"  SOKE AR (ref):   ~3260ms")
print(f"  Speedup (10-st): ~{3260/max(d10,0.1):.0f}×")

# Save
with open(os.path.join(args.output, 'results.json'), 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nResults: {args.output}/results.json")
if not args.no_video: print(f"Videos:  {args.output}/")