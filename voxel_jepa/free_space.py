"""How well does the model know the free space it has not seen yet?

    python voxel_jepa/free_space.py --data data/3rscan_10cm --out runs/free.json MODEL.pt [MODEL.pt ...]

Scored on newly seen free voxels: clearance (distance to the nearest obstacle, capped at 1 m) and whether the Go2 fits.
Compared with a typical value for that height, with trusting the map seen so far (unseen counts as free), and with
adding the same model's predicted occupied voxels to that map and measuring the distance.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import CAP, G, K, NEXT, Net, add_nav, crop, dev, inputs, load, merge, nav_from, observe, sample

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--split", type=Path, default=Path("splits/3rscan.json"))
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--seen", type=int, default=5)
ap.add_argument("models", type=Path, nargs="+")
a = ap.parse_args()
sp, L = json.loads(a.split.read_text()), a.seen
nets = []
for m in a.models:
    w = torch.load(m)
    nets.append(Net(4, "free_emb.weight" in w).to(dev).eval())
    nets[-1].load_state_dict(w)


def room(s):
    d = load(a.data, s)
    add_nav(d)
    return d


def height_guess():
    """Median clearance and share of fits per height, from the training rooms."""
    c, f = [[] for _ in range(G[2])], [[] for _ in range(G[2])]
    for s in sp["train"]:
        d = room(s)
        n, z = d["nav"].cpu().numpy(), np.arange(d["N"]) % d["dim"][2]
        fr = ((d["full"][0][0] == 0) & (d["full"][0][1] > 0)).cpu().numpy()
        for h in range(min(G[2], d["dim"][2])):
            c[h].append(n[0][fr & (z == h) & (n[1] > 0)]); f[h].append(n[2][fr & (z == h) & (n[3] > 0)])
    med = lambda x, g: float(g(np.concatenate(x))) if sum(map(len, x)) else 0.
    return np.array([med(x, np.median) for x in c]), np.array([med(x, np.mean) for x in f])


def seen_map(occ):
    """Clearance and 'fits' score when everything not known to be filled counts as free."""
    from scipy.ndimage import distance_transform_edt as edt
    from common import BODY
    o = occ.copy()
    o[..., :2] = False
    d3 = edt(~o)*.1 if o.any() else np.full(o.shape, 9.)
    col = o[..., BODY].any(-1)
    d2 = edt(~col)*.1 if col.any() else np.full(col.shape, 9.)
    return np.minimum(d3, CAP), np.repeat(np.minimum(d2, CAP)[..., None], o.shape[2], 2)


@torch.no_grad()
def windows(s):
    d, out = room(s), []
    for st in range(0, d["T"]-L-NEXT+1, 10):
        now, full, off = sample(d, st, L, 10)
        nxt = merge(crop(d, observe(d, st+L, st+L+NEXT), off), 10)
        m = ((nxt[0]+nxt[1])[0] > 0) & ((now[0]+now[1])[0] == 0) & (full[1][0] > 0)
        nav = crop(d, d["nav"], off)
        if not (m & (nav[1] > 0)).any() or not now[0].any():
            continue
        x, occ, mm = inputs(now)[None], now[0][0].cpu().numpy() > 0, m.cpu().numpy()
        z = np.nonzero(mm)[2]
        r = {"clear": nav[0][m].cpu().numpy(), "clear_ok": nav[1][m].cpu().numpy() > 0, "fits": nav[2][m].cpu().numpy() > 0, "fits_ok": nav[3][m].cpu().numpy() > 0}
        r["c"], r["f"] = {"height": HC[z]}, {"height": HF[z]}
        c, f = seen_map(occ)
        r["c"]["seen_map"], r["f"]["seen_map"] = c[mm], f[mm]
        for i, net in enumerate(nets):
            with torch.autocast("cuda", torch.float16):
                o = net(x)[0].float()
            p = torch.sigmoid(o[0]).cpu().numpy()
            unknown = ((now[0]+now[1])[0] == 0).cpu().numpy()
            c, f = seen_map(occ | (unknown & (p >= .5)))
            r["c"][f"occupancy_{i}"], r["f"][f"occupancy_{i}"] = c[mm], f[mm]
            if hasattr(net, "free_emb"):
                r["c"][f"free_{i}"], r["f"][f"free_{i}"] = o[1+K][m].clamp(0, CAP).cpu().numpy(), o[2+K][m].cpu().numpy()
                e = torch.nn.functional.normalize(o[3+K:, m].T[:: max(int(m.sum())//400, 1)], dim=1)
                r.setdefault("alike", {})[i] = float((e@e.T).mean())       # 1 = every free voxel has the same embedding
        out.append(r)
    return out


HC, HF = height_guess()
rows = []
for s in sp["test"]:
    rs = windows(s)
    if not rs:
        continue
    cat = lambda *k: np.concatenate([r[k[0]] if len(k) == 1 else r[k[0]][k[1]] for r in rs])
    ok, fo, y, fy = cat("clear_ok"), cat("fits_ok"), cat("clear"), cat("fits")
    e = {"room": s, "clear_voxels": int(ok.sum()), "fits_voxels": int(fo.sum()), "fits_share": float(fy[fo].mean()) if fo.any() else None}
    e["clearance_error_cm"] = {k: float(np.abs(cat("c", k)[ok]-y[ok]).mean()*100) for k in rs[0]["c"]}
    if fo.any() and 0 < fy[fo].mean() < 1:
        e["fits_auc"] = {k: float(roc_auc_score(fy[fo], cat("f", k)[fo])) for k in rs[0]["f"]}
    e["alike"] = {i: float(np.mean([r["alike"][i] for r in rs])) for i in rs[0].get("alike", {})}
    rows.append(e)
rng = np.random.default_rng(0)
a.out.write_text(json.dumps({"models": [str(m) for m in a.models], "rows": rows}, indent=1))
for m in ("clearance_error_cm", "fits_auc"):
    R = [r[m] for r in rows if m in r]
    print(f"\n{m} ({len(R)} rooms)")
    for k in R[0]:
        x, b = np.array([r[k] for r in R]), np.array([r["seen_map"] for r in R])
        bs = (x-b)[rng.integers(0, len(x), (4000, len(x)))].mean(1)
        print(f"  {k:14s}{x.mean():7.3f}  minus seen_map {np.mean(x-b):+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]")
print("free embeddings alike (1 = identical):", {i: round(float(np.mean([r["alike"][i] for r in rows])), 3) for i in rows[0]["alike"]})
