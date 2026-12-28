"""3RScan -> per-frame 20 cm voxel observations with 64-d DINO features. usage: prep3r.py list | pca | run <shard> <nshards>"""
import sys, json, time, zipfile, re, random, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
D = Path("/mnt/ravindu/rvk_HDD/Piumal_sgn_unified/3rscan"); R = Path("/mnt/ravindu/rvk_HDD/Piumal_voxel_jepa/rscan"); V = .2; MAXF = 200; t0 = time.time(); cv2.setNumThreads(1)
if sys.argv[1] == "list":
    m = json.load(open(R/"3RScan.json")); have = set(os.listdir(D)); rng = random.Random(0)
    def nf(s): return sum(x.endswith("pose.txt") for x in zipfile.ZipFile(D/s/"sequence.zip").namelist())
    def pick(t):
        r = sorted(x["reference"] for x in m if x["type"] == t and x["reference"] in have)
        with ThreadPoolExecutor(8) as ex: n = list(ex.map(nf, r))
        r = [s for s, k in zip(r, n) if k >= 100]; rng.shuffle(r); return r
    v, t = pick("validation"), pick("train"); sp = {"test": v[:30], "val": v[30:], "train": t[:100]}
    json.dump(sp, open(R/"split.json", "w"), indent=1); print({k: len(x) for k, x in sp.items()}, "train rooms available", len(t)); sys.exit()
import torch, torch.nn.functional as F
from transformers import AutoModel
sp = json.load(open(R/"split.json"))
net = AutoModel.from_pretrained("facebook/dinov2-with-registers-base", dtype=torch.float16, local_files_only=True).cuda().eval()
mean, std = (torch.tensor(x).cuda().view(1, 3, 1, 1) for x in ([.485, .456, .406], [.229, .224, .225]))
NYU = "unlabeled wall floor cabinet bed chair sofa table door window bookshelf picture counter blinds desk shelves curtain dresser pillow mirror floormat clothes ceiling books refridgerator television paper towel showercurtain box whiteboard person nightstand toilet sink lamp bathtub bag otherstructure otherfurniture otherprop".split()
def opened(s):
    z = zipfile.ZipFile(D/s/"sequence.zip"); info = z.read("_info.txt").decode(); K = [[float(x) for x in re.search(f"m_calibration{c}Intrinsic = (.*)", info)[1].split()] for c in ("Depth", "Color")]
    return {n: z.read(n) for n in z.namelist() if n.startswith("frame") and int(n[6:12]) < MAXF}, K, len([n for n in z.namelist() if n.endswith("pose.txt")])
def frame(raw, K, i):
    kd, kc = K; T = np.array(raw[f"frame-{i:06d}.pose.txt"].split(), float).reshape(4, 4); d = cv2.imdecode(np.frombuffer(raw[f"frame-{i:06d}.depth.pgm"], np.uint8), -1)[::2, ::2]/1000.
    rgb = cv2.imdecode(np.frombuffer(raw[f"frame-{i:06d}.color.jpg"], np.uint8), 1)[..., ::-1]; h, w = rgb.shape[:2]
    if not np.isfinite(T).all(): return None
    v, u = np.nonzero((d > .1) & (d < 6)); z = d[v, u]; c = np.stack([(u*2-kd[2])/kd[0]*z, (v*2-kd[6])/kd[5]*z, z], -1)
    uv = np.stack([kc[0]*c[:, 0]/z+kc[2], kc[5]*c[:, 1]/z+kc[6]], -1); ok = ((uv >= 0) & (uv < [w, h])).all(1); c, uv = c[ok], uv[ok]
    g = uv/[w, h]*2-1; up = T[:3, :3].T@[0, 0, 1.]; k = 0                                  # turn the picture upright before DINO
    if abs(up[0]) > abs(up[1]): k = 1 if up[0] > 0 else 3
    elif up[1] > 0: k = 2
    g = {0: g, 1: np.stack([g[:, 1], -g[:, 0]], -1), 2: -g, 3: np.stack([-g[:, 1], g[:, 0]], -1)}[k]; rgb = np.rot90(rgb, k).copy()
    p = c@T[:3, :3].T+T[:3, 3]; ks = np.arange(.1, 6, .1)[None]; a, b = np.nonzero(ks < c[:, 2:]-.2); fr = (c[a]/c[a, 2:]*ks[0, b][:, None])@T[:3, :3].T+T[:3, 3]
    return rgb, g, p, fr, T
@torch.no_grad()
def dino(rgb, g):
    x = torch.tensor(rgb).cuda().permute(2, 0, 1)[None].float()/255; H, W = (n//14*14 for n in x.shape[2:])
    f = F.normalize(net(((F.interpolate(x, (H, W), mode="bilinear", antialias=True)-mean)/std).half()).last_hidden_state[:, 5:].float(), dim=-1).transpose(1, 2).reshape(1, 768, H//14, W//14)
    return F.grid_sample(f, torch.tensor(g, dtype=torch.float32).cuda()[None, None], align_corners=False)[0, :, 0].T
if sys.argv[1] == "pca":
    def some(s):
        raw, K, n = opened(s); return [frame(raw, K, i) for i in np.linspace(0, min(n, MAXF)-1, 8).astype(int)]
    X = []
    with ThreadPoolExecutor(6) as ex:
        for j, fs in enumerate(ex.map(some, sp["train"])):
            for f in fs:
                if f is None or len(f[2]) < 100: continue
                q = torch.tensor(np.floor(f[2]/V).astype(int)); _, iv = torch.unique(q, dim=0, return_inverse=True); iv = iv.cuda(); n = torch.bincount(iv).float()
                X.append(torch.zeros(len(n), 768).cuda().index_add_(0, iv, dino(f[0], f[1]))[n >= 5]/n[n >= 5, None])
                if j == 0 and f is fs[0]: cv2.imwrite(str(R/"upright_check.jpg"), f[0][..., ::-1])
    X = torch.cat(X); mu = X.mean(0); e, U = torch.linalg.eigh((X-mu).T@(X-mu)/len(X)); PC = U.flip(1)[:, :64].T; torch.save({"mu": mu.cpu(), "PC": PC.cpu(), "sd": ((X-mu)@PC.T).std().cpu()}, R/"pca.pt")
    print("pca from", len(X), "voxels, variance kept %.2f" % (e.flip(0)[:64].sum()/e.sum()).item(), f"{time.time()-t0:.0f}s"); sys.exit()
pc = {k: v.cuda() for k, v in torch.load(R/"pca.pt").items()}; (R/"data").mkdir(exist_ok=True)
todo = [s for s in sp["test"]+sp["val"]+sp["train"]][int(sys.argv[2])::int(sys.argv[3])]
def ready(s):
    raw, K, n = opened(s); L = open(D/s/"labels.instances.annotated.v2.ply").read().split("\n"); nv = int(next(l for l in L[:20] if "element vertex" in l).split()[-1]); h = L.index("end_header")
    a = np.array([l.split() for l in L[h+1:h+1+nv]], float); return s, [frame(raw, K, i) for i in range(min(n, MAXF))], a[:, :3], a[:, 8].astype(int)
with ThreadPoolExecutor(3) as ex:
    it = [ex.submit(ready, s) for s in todo[:3]]; nxt = 3
    while it:
        s, fs, xyz, nyu = it.pop(0).result()
        if nxt < len(todo): it.append(ex.submit(ready, todo[nxt])); nxt += 1
        fs = [f for f in fs if f is not None]; allp = np.concatenate([f[2][::4] for f in fs]); lo, hi = np.percentile(allp, .5, 0), np.percentile(allp, 99.5, 0)
        if (nyu == 2).sum() > 100: lo[2] = np.median(xyz[nyu == 2, 2])
        lo = lo-np.array([V, V, V/2]); dim = np.maximum(np.ceil((hi-lo)/V).astype(int)+1, 4)
        def key(p): g = np.floor((p-lo)/V).astype(int); ok = ((g >= 0) & (g < dim)).all(1); return g[:, 0]*dim[1]*dim[2]+g[:, 1]*dim[2]+g[:, 2], ok
        hf, hk, hn, hs, ff, fk = [], [], [], [], [], []
        for i, (rgb, g, p, fr, T) in enumerate(fs):
            if len(p) < 50: continue
            k, good = key(p); u, iv = np.unique(k[good], return_inverse=True); iv = torch.tensor(iv.reshape(-1)).cuda(); f = dino(rgb, g)[torch.tensor(good).cuda()]; n = torch.bincount(iv, minlength=len(u))
            m = torch.zeros(len(u), 768).cuda().index_add_(0, iv, f)/n[:, None]; hf.append(np.full(len(u), i)); hk.append(u); hn.append(n.cpu().numpy()); hs.append(((m-pc["mu"])@pc["PC"].T/pc["sd"]).half().cpu().numpy())
            k, good = key(fr); u = np.unique(k[good]); ff.append(np.full(len(u), i)); fk.append(u)
        k, good = key(xyz); pairs, cnt = np.unique(np.stack([k[good], nyu[good]], 1), axis=0, return_counts=True); o = np.argsort(cnt); lab = np.zeros(dim.prod(), int); lab[pairs[o, 0]] = pairs[o, 1]
        np.savez(R/"data"/f"{s}.npz", dim=dim, lo=lo, T=len(fs), hf=np.concatenate(hf), hk=np.concatenate(hk), hn=np.concatenate(hn), hs=np.concatenate(hs), ff=np.concatenate(ff), fk=np.concatenate(fk), lab=lab)
        print(s[:8], "dim", dim, "frames", len(fs), "hits/frame", len(np.concatenate(hk))//len(fs), f"{time.time()-t0:.0f}s", flush=True)
