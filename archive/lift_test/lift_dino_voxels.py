"""Lift DINOv2 patch features of a Replica RGB-D walk into voxels, then test whether they separate objects.

Ground-truth object ids are used only for scoring. No SAM, no detector, no names.
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="room_0"); ap.add_argument("--frames", type=int, default=200)
ap.add_argument("--px", type=int, default=4); ap.add_argument("--out", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--model", default="facebook/dinov2-with-registers-base")
a = ap.parse_args()
sys.path.insert(0, a.repo)
from evaluation.replica_gt import load_replica_gt
D = Path("/home/ravindu/dataset/Replica"); S = D/"nice_slam/Replica"/a.scene.replace("_", "")
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
t0 = time.time(); log = lambda *m: print(f"[{time.time()-t0:5.1f}s]", *m, flush=True)
cam = json.loads((S.parent/"cam_params.json").read_text())["camera"]
poses = np.loadtxt(S/"traj.txt").reshape(-1, 4, 4)
ids = np.linspace(0, len(poses)-1, a.frames).astype(int)
BASE = 0.05

# ---- geometry: sampled pixels -> world points
vv, uu = np.mgrid[a.px//2:int(cam["h"]):a.px, a.px//2:int(cam["w"]):a.px]
def load(i):
    rgb = cv2.imread(str(S/f"results/frame{i:06d}.jpg"))[..., ::-1]
    z = cv2.imread(str(S/f"results/depth{i:06d}.png"), -1)[vv, uu]/cam["scale"]
    ok = (z > .1) & (z < 6)
    p = np.stack([(uu-cam["cx"])*z/cam["fx"], (vv-cam["cy"])*z/cam["fy"], z], -1)[ok]
    return rgb, ok, (p@poses[i][:3, :3].T+poses[i][:3, 3]).astype(np.float32)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(6) as ex: data = list(ex.map(load, ids))
log("loaded", len(data), "frames")
allp = np.concatenate([d[2] for d in data]); lo = np.floor(allp.min(0)/.2)*.2   # origin shared by all voxel sizes
vox = np.floor((allp-lo)/BASE+1e-4).astype(np.int64); dim = vox.max(0)+1
key = vox[:, 0]*dim[1]*dim[2]+vox[:, 1]*dim[2]+vox[:, 2]
ukey, inv = np.unique(key, return_inverse=True); inv = inv.reshape(-1)
ijk = np.stack([ukey//(dim[1]*dim[2]), ukey//dim[2] % dim[1], ukey % dim[2]], 1)
log("points", len(allp), "5 cm voxels", len(ukey))

# ---- DINO features -> voxel sums
from transformers import AutoModel
dev = "cuda"; m = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
mean, std = (torch.tensor(x, device=dev).view(1, 3, 1, 1) for x in ([.485, .456, .406], [.229, .224, .225]))
P = m.config.patch_size; H, W = int(cam["h"])//P*P, int(cam["w"])//P*P; C = m.config.hidden_size
reg = getattr(m.config, "num_register_tokens", 0)
fs = torch.zeros(len(ukey), C, device=dev); cs = torch.zeros(len(ukey), 3, device=dev); n = torch.zeros(len(ukey), device=dev)
grid = torch.tensor(np.stack([(uu+.5)/cam["w"]*2-1, (vv+.5)/cam["h"]*2-1], -1), dtype=torch.float32, device=dev)[None]
o = 0; dt = []
with torch.no_grad():
    for rgb, ok, p in data:
        x = torch.tensor(rgb.copy(), device=dev).permute(2, 0, 1)[None].float()/255
        torch.cuda.synchronize(); t = time.time()
        f = m(((F.interpolate(x, (H, W), mode="bilinear", antialias=True)-mean)/std).half()).last_hidden_state[:, 1+reg:].float()
        f = F.normalize(f, dim=-1).transpose(1, 2).reshape(1, C, H//P, W//P)
        okt = torch.tensor(ok, device=dev); j = torch.tensor(inv[o:o+len(p)], device=dev); o += len(p)
        fs.index_add_(0, j, F.grid_sample(f, grid, align_corners=False)[0].permute(1, 2, 0)[okt])
        torch.cuda.synchronize(); dt.append(time.time()-t)
        cs.index_add_(0, j, F.grid_sample(x, grid, align_corners=False)[0].permute(1, 2, 0)[okt])
        n.index_add_(0, j, torch.ones(len(j), device=dev))
log(f"features done; {1e3*np.median(dt[5:]):.0f} ms/frame DINO+lift, peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
fs, cs, n = fs.cpu().numpy(), cs.cpu().numpy(), n.cpu().numpy(); del m; torch.cuda.empty_cache()

gt = load_replica_gt(D/"extracted"/a.scene); log("ground truth loaded")
d = cKDTree(gt.xyz[::10]).query(allp[::2000])[0]
res = {"scene": a.scene, "frames": a.frames, "ms_per_frame": 1e3*float(np.median(dt[5:])), "depth_to_mesh_median_m": float(np.median(d)), "sizes": {}}
log(f"depth-to-mesh median {np.median(d)*1e3:.1f} mm")

from sklearn.metrics import roc_auc_score, adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import coo_matrix
rng = np.random.default_rng(0)
def unit(x): return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
def pool(k):
    q = ijk//k; dm = dim//k+1; kk = q[:, 0]*dm[1]*dm[2]+q[:, 1]*dm[2]+q[:, 2]
    u, iv = np.unique(kk, return_inverse=True); iv = iv.reshape(-1); M = coo_matrix((np.ones(len(iv)), (iv, np.arange(len(iv)))), (len(u), len(iv))).tocsr()
    w = M@n; keep = w >= 5
    g = np.floor((gt.xyz-lo)/(BASE*k)+1e-4).astype(np.int64); inside = ((g >= 0) & (g < dm)).all(1)
    gk = g[inside, 0]*dm[1]*dm[2]+g[inside, 1]*dm[2]+g[inside, 2]; pos = np.searchsorted(u, gk).clip(0, len(u)-1); hit = u[pos] == gk
    oid = gt.object_id[inside][hit]; oids, oi = np.unique(oid, return_inverse=True)
    votes = coo_matrix((np.ones(hit.sum()), (pos[hit], oi.reshape(-1))), (len(u), len(oids))).tocsr()
    lab = np.where(np.asarray(votes.sum(1)).ravel() > 0, oids[np.asarray(votes.argmax(1)).ravel()], -1)
    q = np.stack([u//(dm[1]*dm[2]), u//dm[2] % dm[1], u % dm[2]], 1)
    return q[keep], (M@fs)[keep]/w[keep, None], (M@cs)[keep]/w[keep, None], lab[keep]
for k in (1, 2, 4):
    q, f, c, lab = pool(k); size = BASE*k; X = unit(f-f.mean(0)); Cc = unit(c-c.mean(0))
    kind = np.array([gt.kind(l) if l >= 0 else "ignored" for l in lab]); obj = kind == "countable"
    r = {"voxels": len(q), "object_voxels": int(obj.sum()), "objects": len(set(lab[obj]))}
    I = np.flatnonzero(obj); tr = cKDTree(q[I]*size)
    # hard test: same or different object, for voxel pairs 0.2-0.5 m apart
    pr = tr.query_pairs(.5, output_type="ndarray") if k > 1 else np.stack([rng.integers(0, len(I), 6_000_000), rng.integers(0, len(I), 6_000_000)], 1)
    dd = np.linalg.norm((q[I[pr[:, 0]]]-q[I[pr[:, 1]]])*size, axis=1); pr = pr[(dd >= .199) & (dd <= .5)]
    if len(pr) > 300000: pr = pr[rng.choice(len(pr), 300000, False)]
    A, B = I[pr[:, 0]], I[pr[:, 1]]; same = lab[A] == lab[B]
    r["near_pair_auc"] = {"dino": float(roc_auc_score(same, (X[A]*X[B]).sum(1))), "colour": float(roc_auc_score(same, (Cc[A]*Cc[B]).sum(1))), "n": len(pr), "same_frac": float(same.mean())}
    # naming by examples: nearest class prototype, the object itself left out
    os_ = [o_ for o_ in np.unique(lab[obj]) if (lab == o_).sum() >= 3]; cl = [gt.label(o_) for o_ in os_]; mu = unit(np.stack([X[lab == o_].mean(0) for o_ in os_]))
    ok = tot = 0
    for i, ci in enumerate(cl):
        if cl.count(ci) < 2: continue
        cand = sorted(set(cl)); sc = [mu[i]@unit(mu[[j for j in range(len(cl)) if cl[j] == cc and j != i]].mean(0)[None])[0] for cc in cand]
        tot += 1; ok += cand[int(np.argmax(sc))] == ci
    r["name_by_example"] = {"correct": ok, "of": tot, "classes": len(set(cl))}
    # approach 1: join neighbouring voxels with similar features
    if k > 1:
        e = cKDTree(q).query_pairs(1.75, output_type="ndarray"); con = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(q), len(q))); con = con+con.T
        r["grouping"] = {}
        for nm, Z in (("dino", X), ("colour", Cc)):
            rows = []
            for th in (.3, .4, .5, .6, .7, .8, .9):
                g = AgglomerativeClustering(None, metric="cosine", linkage="average", connectivity=con, distance_threshold=th).fit_predict(Z)
                iou = []
                for o_ in os_:
                    s = lab == o_; gs, nn = np.unique(g[s], return_counts=True); iou.append(max(x/((g == y).sum()+s.sum()-x) for y, x in zip(gs, nn)))
                iou = np.array(iou); rows.append({"th": th, "groups": int(g.max()+1), "ari_objects": float(adjusted_rand_score(lab[obj], g[obj])), "found_iou50": int((iou > .5).sum()), "of": len(iou), "mean_iou": float(iou.mean())})
                if nm == "dino" and (rows[-1]["found_iou50"], rows[-1]["mean_iou"]) >= max((x["found_iou50"], x["mean_iou"]) for x in rows): best = g
            r["grouping"][nm] = rows
        r["found_best"] = [gt.label(o_) for o_ in os_ if (lambda s: max((s & (best == y)).sum()/(s | (best == y)).sum() for y in np.unique(best[s])) > .5)(lab == o_)]
    else: best = np.zeros(len(q), int)
    res["sizes"][f"{size:.2f}"] = r; log(size, json.dumps(r))
    np.savez_compressed(out/f"{a.scene}_{int(size*100):02d}cm.npz", ijk=q, origin=lo, size=size, dino=f.astype(np.float16), rgb=c, gt_object=lab, group=best)
    if k == 1: vis = (q, X, c, lab)
    if k == 2: g10 = (q, best)
(out/f"{a.scene}_metrics.json").write_text(json.dumps(res, indent=1))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
q, X, c, lab = vis; U, s, Vt = np.linalg.svd(X[::4], full_matrices=False); pc = X@Vt[:3].T
pc = (pc-np.percentile(pc, 2, 0))/(np.percentile(pc, 98, 0)-np.percentile(pc, 2, 0)); pal = rng.random((5000, 3))*.85+.1
top = np.percentile(q[:, 2], 97)-8
fig, ax = plt.subplots(2, 2, figsize=(16, 11))
def draw(x, q, col, sz, ttl):
    s = q[:, 2]*sz < top*BASE; o = np.argsort(q[s, 2]); x.scatter(q[s][o, 0]*sz, q[s][o, 1]*sz, c=col[s][o].clip(0, 1), s=(sz/.05)**2*9, marker="s", lw=0); x.set_aspect("equal"); x.set_title(ttl); x.axis("off")
draw(ax[0, 0], q, c, .05, "Colour (from above, ceiling removed)"); draw(ax[0, 1], q, pc, .05, "DINO features, 5 cm voxels")
draw(ax[1, 0], q, pal[lab % 5000], .05, "True objects"); draw(ax[1, 1], g10[0], pal[g10[1] % 5000], .1, "Groups found from DINO, 10 cm voxels")
plt.tight_layout(); plt.savefig(out/f"{a.scene}.png", dpi=80); log("done")
