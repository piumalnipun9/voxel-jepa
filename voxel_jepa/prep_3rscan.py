"""3RScan scans -> per-frame voxel observations with 64-d DINOv2 features.

    python prep_3rscan.py --scans DIR --split splits/3rscan.json --pca pca.pt --out OUT --voxel 0.10 --shard 0/5

For every frame: which voxels were hit (count + mean feature) and which were seen to be empty.
The PCA file was fitted on the 100 training rooms only (archive/3rscan_20cm/prep3r.py pca).
"""
import argparse, json, re, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("--scans", type=Path, required=True)
ap.add_argument("--split", type=Path, required=True)
ap.add_argument("--pca", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--voxel", type=float, default=.10)
ap.add_argument("--max_frames", type=int, default=200)
ap.add_argument("--shard", default="0/1")
a = ap.parse_args()
V, t0 = a.voxel, time.time()
cv2.setNumThreads(1)
FREE_STRIDE, FREE_STEP, FREE_MARGIN, MAX_DEPTH = 4, V/2, .15, 6.


def read_scan(s):
    z = zipfile.ZipFile(a.scans/s/"sequence.zip")
    info = z.read("_info.txt").decode()
    K = [[float(x) for x in re.search(f"m_calibration{c}Intrinsic = (.*)", info)[1].split()] for c in ("Depth", "Color")]
    raw = {n: z.read(n) for n in z.namelist() if n.startswith("frame") and int(n[6:12]) < a.max_frames}
    lines = open(a.scans/s/"labels.instances.annotated.v2.ply").read().split("\n")
    nv = int(next(l for l in lines[:20] if "element vertex" in l).split()[-1])
    h = lines.index("end_header")
    ply = np.array([l.split() for l in lines[h+1:h+1+nv]], float)
    T = sum(n.endswith("pose.txt") for n in raw)
    return s, [f for f in (read_frame(raw, K, i) for i in range(T)) if f is not None], ply[:, :3], ply[:, 6].astype(int), ply[:, 8].astype(int)


def read_frame(raw, K, i):
    kd, kc = K
    T = np.array(raw[f"frame-{i:06d}.pose.txt"].split(), float).reshape(4, 4)
    if not np.isfinite(T).all():
        return None
    d = cv2.imdecode(np.frombuffer(raw[f"frame-{i:06d}.depth.pgm"], np.uint8), -1)/1000.
    rgb = cv2.imdecode(np.frombuffer(raw[f"frame-{i:06d}.color.jpg"], np.uint8), 1)[..., ::-1]
    h, w = rgb.shape[:2]
    v, u = np.nonzero((d > .1) & (d < MAX_DEPTH))
    z = d[v, u]
    c = np.stack([(u-kd[2])/kd[0]*z, (v-kd[6])/kd[5]*z, z], -1)
    uv = np.stack([kc[0]*c[:, 0]/z+kc[2], kc[5]*c[:, 1]/z+kc[6]], -1)
    ok = ((uv >= 0) & (uv < [w, h])).all(1)
    sub = c[(u % FREE_STRIDE == 0) & (v % FREE_STRIDE == 0)]
    c, g = c[ok], uv[ok]/[w, h]*2-1
    up = T[:3, :3].T@[0, 0, 1.]                      # turn the picture upright before DINO
    k = (1 if up[0] > 0 else 3) if abs(up[0]) > abs(up[1]) else (2 if up[1] > 0 else 0)
    g = {0: g, 1: np.stack([g[:, 1], -g[:, 0]], -1), 2: -g, 3: np.stack([-g[:, 1], g[:, 0]], -1)}[k]
    steps = np.arange(.1, MAX_DEPTH, FREE_STEP)[None]
    i_, j_ = np.nonzero(steps < sub[:, 2:]-FREE_MARGIN)
    world = lambda p: p@T[:3, :3].T+T[:3, 3]
    return np.rot90(rgb, k).copy(), g, world(c), world(sub[i_]/sub[i_, 2:]*steps[0, j_][:, None])


net = AutoModel.from_pretrained("facebook/dinov2-with-registers-base", dtype=torch.float16, local_files_only=True).cuda().eval()
mean, std = (torch.tensor(x).cuda().view(1, 3, 1, 1) for x in ([.485, .456, .406], [.229, .224, .225]))
pc = {k: v.cuda() for k, v in torch.load(a.pca).items()}


@torch.no_grad()
def dino(rgb, g):
    x = torch.tensor(rgb).cuda().permute(2, 0, 1)[None].float()/255
    H, W = (n//14*14 for n in x.shape[2:])
    f = net(((F.interpolate(x, (H, W), mode="bilinear", antialias=True)-mean)/std).half()).last_hidden_state[:, 5:].float()
    f = F.normalize(f, dim=-1).transpose(1, 2).reshape(1, 768, H//14, W//14)
    return F.grid_sample(f, torch.tensor(g, dtype=torch.float32).cuda()[None, None], align_corners=False)[0, :, 0].T


def process(s, frames, xyz, obj, nyu):
    pts = np.concatenate([f[2][::16] for f in frames])
    lo, hi = np.percentile(pts, .5, 0), np.percentile(pts, 99.5, 0)
    if (nyu == 2).sum() > 100:
        lo[2] = np.median(xyz[nyu == 2, 2])          # floor height
    lo = lo-np.array([V, V, V/2])
    dim = np.maximum(np.ceil((hi-lo)/V).astype(int)+1, 8)
    dim += dim % 2                                   # even, so 2x2x2 blocks line up

    def key(p):
        g = np.floor((p-lo)/V).astype(int)
        ok = ((g >= 0) & (g < dim)).all(1)
        g = g[ok]
        return g[:, 0]*dim[1]*dim[2]+g[:, 1]*dim[2]+g[:, 2], ok

    out = {k: [] for k in ("hf", "hk", "hn", "hs", "ff", "fk")}
    for i, (rgb, g, p, free) in enumerate(frames):
        if len(p) < 200:
            continue
        k, ok = key(p)
        u, iv = np.unique(k, return_inverse=True)
        iv = torch.tensor(iv.reshape(-1)).cuda()
        n = torch.bincount(iv, minlength=len(u))
        m = torch.zeros(len(u), 768).cuda().index_add_(0, iv, dino(rgb, g)[torch.tensor(ok).cuda()])/n[:, None]
        out["hf"].append(np.full(len(u), i, np.int16)); out["hk"].append(u.astype(np.int32)); out["hn"].append(n.cpu().numpy().astype(np.int32))
        out["hs"].append(((m-pc["mu"])@pc["PC"].T/pc["sd"]).half().cpu().numpy())
        u = np.unique(key(free)[0])
        out["ff"].append(np.full(len(u), i, np.int16)); out["fk"].append(u.astype(np.int32))
    k, ok = key(xyz)                                 # label votes: voxel, class, object id, count
    votes, cnt = np.unique(np.stack([k, nyu[ok], obj[ok]], 1), axis=0, return_counts=True)
    np.savez(a.out/f"{s}.npz", voxel=V, dim=dim, lo=lo, T=len(frames), votes=np.c_[votes, cnt], **{k: np.concatenate(v) for k, v in out.items()})
    print(s[:8], "dim", dim, "frames", len(frames), "hits/frame", sum(map(len, out["hk"]))//len(frames), "free/frame", sum(map(len, out["fk"]))//len(frames), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    sp = json.loads(a.split.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    i, n = map(int, a.shard.split("/"))
    todo = [s for s in (sp["test"]+sp["val"]+sp["train"])[i::n] if not (a.out/f"{s}.npz").exists()]
    with ThreadPoolExecutor(2) as ex:
        q = [ex.submit(read_scan, s) for s in todo[:2]]
        nxt = 2
        while q:
            r = q.pop(0).result()
            if nxt < len(todo):
                q.append(ex.submit(read_scan, todo[nxt])); nxt += 1
            process(*r)
    print("SHARD DONE", a.shard, flush=True)
