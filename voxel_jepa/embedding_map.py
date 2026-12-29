"""Do predicted embeddings tell objects apart the way DINO does?

    python voxel_jepa/embedding_map.py --data data/3rscan_10cm --model runs/main/10cm_dino_r100_st4000_s0.pt --out runs/map --scans 3RSCAN_DIR

Each voxel's predicted embedding is the mean over the moments (5 frames seen) when it was still unseen but about to
come into view. Compared with its real DINO embedding and with copying the nearest seen voxel.
Only truly occupied voxels are used, so this measures the embeddings, not the occupancy prediction.
"""
import argparse, json, re, zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import G, K, NEXT, NYU, Net, crop, crop_full, dev, inputs, is_object, load, merge, observe, sample

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--model", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--scans", type=Path, required=True)
ap.add_argument("--split", type=Path, default=Path("splits/3rscan.json"))
ap.add_argument("--seen", type=int, default=5)
ap.add_argument("--maps", type=int, default=3)
a = ap.parse_args()
MIN_OBJECT = 10                                        # voxels
SOURCES = ("dino", "predicted", "copy")
rng = np.random.default_rng(0)
w = torch.load(a.model)
net = Net(4, "free_emb.weight" in w).to(dev)
net.load_state_dict(w)
net.eval()


@torch.no_grad()
def predict_room(s):
    d = load(a.data, s)
    N, L = d["N"], a.seen
    acc = {k: torch.zeros(N, K, device=dev) for k in ("predicted", "copy")}
    cnt = torch.zeros(N, device=dev)
    ids = torch.arange(1, N+1, device=dev).double()[None]
    for st in range(0, d["T"]-L-NEXT+1, 5):
        now, full, off = sample(d, st, L, 10)
        nxt = merge(crop(d, observe(d, st+L, st+L+NEXT), off), 10)
        m = (nxt[0][0] > 0) & (full[0][0] > 0) & ((now[0]+now[1])[0] == 0)
        if not m.any() or not now[0].any():
            continue
        with torch.autocast("cuda", torch.float16):
            o = net(inputs(now)[None])[0, 1:1+K].float()
        i = tuple(torch.tensor(x, device=dev) for x in edt(~(now[0][0] > 0).cpu().numpy(), return_distances=False, return_indices=True))
        v = crop(d, ids, off)[0][m].long()-1
        acc["predicted"].index_add_(0, v, F.normalize(o.movedim(0, -1)[m], dim=1))
        acc["copy"].index_add_(0, v, F.normalize(now[2][(slice(None), *i)].movedim(0, -1)[m], dim=1))
        cnt[v] += 1
    v = (cnt > 0).nonzero()[:, 0]
    e = {k: F.normalize(x[v], dim=1).cpu().numpy() for k, x in acc.items()}
    e["dino"] = F.normalize(d["full"][1][:, v].T.float(), dim=1).cpu().numpy()
    z = np.load(a.data/f"{s}.npz")
    best = {}                                          # voxel -> (count, class, object)
    for vox, c, o, n in z["votes"]:
        if n > best.get(vox, (0,))[0]:
            best[vox] = (n, c, o)
    v = v.cpu().numpy()
    lab = np.array([best.get(x, (0, 0, 0))[1:] for x in v])
    n_occ = int((d["full"][0][0] > 0).sum())
    return {"room": s, "xyz": np.stack(np.unravel_index(v, d["dim"]), 1), "cls": lab[:, 0], "obj": np.where(lab[:, 1] > 0, lab[:, 1], -1), "emb": e,
            "coverage": len(v)/n_occ, "lo": z["lo"], "dim": d["dim"], "T": d["T"]}


def edges(xyz, dim):
    """Pairs of touching voxels (26 neighbours)."""
    grid = np.full(np.array(dim)+2, -1)
    grid[tuple((xyz+1).T)] = np.arange(len(xyz))
    out = []
    for o in np.ndindex(3, 3, 3):
        o = np.array(o)-1
        if tuple(o) > (0, 0, 0):
            j = grid[tuple((xyz+1+o).T)]
            out.append(np.stack([np.flatnonzero(j >= 0), j[j >= 0]]))
    return np.concatenate(out, 1)


def group(e, E, th):
    k = (e[E[0]]*e[E[1]]).sum(1) >= th
    return connected_components(coo_matrix((np.ones(k.sum()), E[:, k]), shape=(len(e),)*2), directed=False)[1]


def found(g, obj):
    """Share of real objects recovered by one group with overlap (IoU) of at least one half."""
    ids = [o for o in np.unique(obj) if (obj == o).sum() >= MIN_OBJECT]
    size, hit = np.bincount(g), 0
    for o in ids:
        c = np.bincount(g[obj == o], minlength=len(size))
        b = c.argmax()
        hit += c[b]/(size[b]+(obj == o).sum()-c[b]) >= .5
    return hit, len(ids)


def objects_only(r):
    m = is_object[r["cls"]] & (r["obj"] > 0)
    return r["xyz"][m], r["obj"][m], r["cls"][m], {k: v[m] for k, v in r["emb"].items()}


def measure(r):
    xyz, obj, cls, emb = objects_only(r)
    ids = [o for o in np.unique(obj) if (obj == o).sum() >= MIN_OBJECT]
    if len(ids) < 3:
        return None
    out = {"objects": len(ids), "coverage": r["coverage"], "chance": 1/len(ids)}
    names = np.array([np.bincount(cls[obj == o]).argmax() for o in ids])
    mean = lambda e: np.stack([(m := e[obj == o].mean(0))/np.linalg.norm(m) for o in ids])
    pick = rng.permutation(len(xyz))[:1500]
    i, j = np.triu_indices(len(pick), 1)
    i, j = pick[i], pick[j]
    dist = np.linalg.norm((xyz[i]-xyz[j])*.1, axis=1)
    same = obj[i] == obj[j]
    use = same | (cls[i] != cls[j])                    # same object against another kind of object
    near = use & (dist > .2) & (dist < 1)
    S = {k: (emb[k][i]*emb[k][j]).sum(1) for k in SOURCES}
    auc = lambda m, x: float(roc_auc_score(same[m], x[m])) if len(np.unique(same[m])) == 2 else np.nan
    out["same_vs_other"] = {**{k: auc(use, S[k]) for k in SOURCES}, "distance": auc(use, -dist)}
    out["same_vs_other_near"] = {**{k: auc(near, S[k]) for k in SOURCES}, "distance": auc(near, -dist)}
    out["same_mean_cos"] = {k: float(S[k][same].mean()) for k in SOURCES}
    out["other_mean_cos"] = {k: float(S[k][cls[i] != cls[j]].mean()) for k in SOURCES}
    out["pattern_like_dino"] = {k: float(spearmanr(S["dino"], S[k])[0]) for k in ("predicted", "copy")}
    out["cos_to_own_dino"] = {k: float((emb[k]*emb["dino"]).sum(1).mean()) for k in ("predicted", "copy")}
    D = mean(emb["dino"])
    for k in ("predicted", "copy"):                    # whose real embedding does the object's prediction look most like?
        b = (mean(emb[k])@D.T).argmax(1)
        out.setdefault("finds_itself", {})[k] = float((b == np.arange(len(ids))).mean())
        out.setdefault("finds_same_kind", {})[k] = float((names[b] == names).mean())
    return out


sp = json.loads(a.split.read_text())
test, val = ([predict_room(s) for s in sp[k]] for k in ("test", "val"))
TH = np.arange(.3, 1, .05)
total = lambda rs, k, th: np.sum([found(group(objects_only(r)[3][k], edges(objects_only(r)[0], r["dim"]), th), objects_only(r)[1]) for r in rs if len(objects_only(r)[0])], 0)
th = {k: float(max(TH, key=lambda t: total(val, k, t)[0])) for k in SOURCES}      # chosen on the 10 threshold rooms
grouping = {k: [int(x) for x in total(test, k, th[k])] for k in SOURCES}
grouping["touching_only"] = [int(x) for x in total(test, "dino", -2)]
rows = {r["room"]: m for r in test if (m := measure(r))}
average = lambda rows: {k: ({q: float(np.nanmean([m[k][q] for m in rows.values()])) for q in v} if isinstance(v, dict) else float(np.mean([m[k] for m in rows.values()]))) for k, v in next(iter(rows.values())).items()}
avg, val_avg = average(rows), average({r["room"]: m for r in val if (m := measure(r))})
a.out.mkdir(parents=True, exist_ok=True)
(a.out/"embedding_map.json").write_text(json.dumps({"rooms": len(rows), "average": avg, "val_average": val_avg, "thresholds": th, "objects_found": grouping, "per_room": rows}, indent=1))
short = lambda v: {k: {q: round(x, 3) for q, x in v[k].items()} for k in ("same_vs_other", "same_vs_other_near", "other_mean_cos", "pattern_like_dino", "cos_to_own_dino", "finds_itself", "finds_same_kind")}
print("VAL", json.dumps(short(val_avg))); print("TEST rooms", len(rows), json.dumps(short(avg))); print("thresholds", th, "objects found", grouping)


def real_colours(r):
    """Mean camera colour per voxel, only to make the map recognisable."""
    z = zipfile.ZipFile(a.scans/r["room"]/"sequence.zip")
    info = z.read("_info.txt").decode()
    kd, kc = ([float(x) for x in re.search(f"m_calibration{c}Intrinsic = (.*)", info)[1].split()] for c in ("Depth", "Color"))
    dim, N = r["dim"], int(np.prod(r["dim"]))
    s, n = np.zeros((N, 3)), np.zeros(N)
    for i in range(r["T"]):
        try:
            T = np.array(z.read(f"frame-{i:06d}.pose.txt").split(), float).reshape(4, 4)
        except KeyError:
            break
        if not np.isfinite(T).all():
            continue
        d = cv2.imdecode(np.frombuffer(z.read(f"frame-{i:06d}.depth.pgm"), np.uint8), -1)/1000.
        rgb = cv2.imdecode(np.frombuffer(z.read(f"frame-{i:06d}.color.jpg"), np.uint8), 1)[..., ::-1]
        v, u = np.nonzero((d > .1) & (d < 6))
        q = d[v, u]
        c = np.stack([(u-kd[2])/kd[0]*q, (v-kd[6])/kd[5]*q, q], -1)
        x, y = (kc[0]*c[:, 0]/q+kc[2]).astype(int), (kc[5]*c[:, 1]/q+kc[6]).astype(int)
        g = np.floor((c@T[:3, :3].T+T[:3, 3]-r["lo"])/.1).astype(int)
        ok = ((g >= 0) & (g < dim)).all(1) & (x >= 0) & (y >= 0) & (x < rgb.shape[1]) & (y < rgb.shape[0])
        k = np.ravel_multi_index(g[ok].T, dim)
        n += np.bincount(k, minlength=N)
        for c_ in range(3):
            s[:, c_] += np.bincount(k, rgb[y[ok], x[ok], c_], N)
    k = np.ravel_multi_index(r["xyz"].T, dim)
    return (s[k]/np.maximum(n[k], 1)[:, None]).astype(np.uint8)


for r in sorted((r for r in test if r["room"] in rows), key=lambda r: -rows[r["room"]]["objects"])[:a.maps]:   # rule: most labelled objects
    m = is_object[r["cls"]] & (r["obj"] > 0)
    E, g = edges(r["xyz"][m], r["dim"]), {}
    for k in ("dino", "predicted"):
        g["group_"+k] = np.full(len(m), -1)
        g["group_"+k][m] = group(r["emb"][k][m], E, th[k])
    np.savez(a.out/f"map_{r['room'][:8]}.npz", xyz=r["xyz"], cls=r["cls"], obj=r["obj"], rgb=real_colours(r), **{k: v.astype(np.float16) for k, v in r["emb"].items()}, **g)
    print("map", r["room"][:8], len(m), "voxels", json.dumps({k: rows[r["room"]][k] for k in ("objects", "coverage", "same_vs_other", "finds_itself", "pattern_like_dino")}))
