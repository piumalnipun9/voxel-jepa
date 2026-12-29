"""Predict occupancy and DINO embedding of voxels the robot has not seen yet; score on rooms never trained on.

    python voxel_jepa/train.py --data data/3rscan_10cm --out runs/10cm --voxel 10 --rooms 100 --steps 4000 --seed 0

--voxel 20 trains on the same 10 cm data merged into 2x2x2 blocks. Every model sees the same 6.4 x 6.4 x 3.2 m
area and is scored on the same 20 cm blocks, so voxel sizes can be compared. Models finer than 20 cm are also
scored at their own size (only comparable with the simple guesses at that size).
"""
import argparse, json, subprocess, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as edt
from sklearn.metrics import roc_auc_score

from common import add_nav, G, IGNORED, K, NEXT, Net, crop, crop_full, dev, inputs, is_object, load, merge, observe, place, sample

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--split", type=Path, default=Path("splits/3rscan.json"))
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--voxel", type=int, choices=(10, 20), default=10)
ap.add_argument("--rooms", type=int, default=100)
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--contrast", type=float, default=0, help="weight of the contrastive loss")
ap.add_argument("--cos", type=float, default=1, help="weight of the plain cosine loss")
ap.add_argument("--free", action="store_true", help="also predict free-space values")
ap.add_argument("--no_dino", action="store_true", help="shape-only input")
a = ap.parse_args()
assert not a.free or a.voxel == 10
t0 = time.time()
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)


# ---------------------------------------------------------------- setup
sp = json.loads(a.split.read_text())
pool = sp["train"]
train = pool[:a.rooms] if a.seed == 0 else [pool[i] for i in np.random.default_rng(a.seed).permutation(len(pool))[:a.rooms]]
rooms = {s: load(a.data, s) for s in sp["test"]+sp["val"]+pool}
if a.free:
    for d in rooms.values():
        add_nav(d)
print(f"loaded {len(rooms)} rooms {time.time()-t0:.0f}s gpu {torch.cuda.memory_allocated()/2**30:.1f}GiB", flush=True)
net = Net(3 if a.voxel == 20 else 4, a.free).to(dev)
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps)
scaler = torch.amp.GradScaler()

# ---------------------------------------------------------------- training
def contrast(p, q, room, n=768, t=.1):
    """Within each room, a prediction must resemble the real embeddings in the same way its own real embedding does:
    close to its own and look-alike voxels, far from the rest. Uses no object labels."""
    out = []
    p, q = F.normalize(p, dim=1), F.normalize(q, dim=1)
    for r in room.unique():
        i = (room == r).nonzero()[:, 0]
        i = i[torch.randperm(len(i), device=dev)[:n]]
        if len(i) >= 16:
            goal = (q[i]@q[i].T/t).softmax(1)
            out.append(F.cross_entropy(p[i]@q[i].T/t, goal)+(goal*goal.clamp(min=1e-9).log()).sum(1).mean())     # 0 when perfect
    return torch.stack(out).mean() if out else p.sum()*0


for it in range(a.steps):
    X, Y = [], []
    for _ in range(a.batch):
        d = rooms[train[int(rng.integers(len(train)))]]
        L = int(rng.choice([1, 2, 5, 10, 20]))
        now, full, off = sample(d, int(rng.integers(0, d["T"]-L-NEXT+1)), L, a.voxel, rng)
        new = (full[0]+full[1] > 0) & (now[0]+now[1] == 0)
        x, y = inputs(now, not a.no_dino), torch.cat([new.float(), full[0], full[2]]+([crop(d, d["nav"], off)] if a.free else []))
        r, fl = int(rng.integers(4)), rng.random() < .5
        x, y = (torch.rot90(t, r, (1, 2)) for t in (x, y))
        if fl:
            x, y = x.flip(1), y.flip(1)
        X.append(x); Y.append(y)
    X, Y = torch.stack(X), torch.stack(Y)
    with torch.autocast("cuda", torch.float16):
        o = net(X)
    o = o.float()
    new, occ = Y[:, 0] > 0, Y[:, 1]
    m = new & (occ > 0)
    p, q = o[:, 1:1+K].movedim(1, -1)[m], Y[:, 2:2+K].movedim(1, -1)[m]
    l_occ = F.binary_cross_entropy_with_logits(o[:, 0][new], occ[new])
    l_feat = (1-F.cosine_similarity(p, q)).mean()
    loss = l_occ+a.cos*(l_feat+.1*F.smooth_l1_loss(p, q))
    l_con = l_free = torch.zeros((), device=dev)
    if a.contrast:
        l_con = contrast(p, q, m.nonzero()[:, 0])
        loss = loss+a.contrast*l_con
    if a.free:
        fr, nav = new & (occ == 0), Y[:, 2+K:]
        c, f = fr & (nav[:, 1] > 0), fr & (nav[:, 3] > 0)
        l_free = F.smooth_l1_loss(o[:, 1+K][c], nav[:, 0][c], beta=.1)+.3*F.binary_cross_entropy_with_logits(o[:, 2+K][f], nav[:, 2][f])
        loss = loss+l_free
    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.)
    scaler.step(opt); scaler.update(); sch.step()
    if it % 250 == 0 or it == a.steps-1:
        print(f"{it} occ {l_occ.item():.3f} feat {l_feat.item():.3f} con {l_con.item():.3f} free {l_free.item():.3f} {time.time()-t0:.0f}s", flush=True)
net.eval()


# ---------------------------------------------------------------- scoring
def labels(d, off, vox):
    """Majority class per voxel of the area."""
    v = crop(d, d["votes"].T.float(), off)
    v = F.avg_pool3d(v[None], 2)[0] if vox == 20 else v
    return v.argmax(0)*(v.sum(0) > 0)


class Ruler:
    """Simple guesses and class examples, always from the same 100 training rooms."""
    def __init__(s, vox):
        s.vox, Z = vox, G[2]*10//vox
        o, n, hf, pf = torch.zeros(Z, device=dev), torch.zeros(Z, device=dev), torch.zeros(Z, K, device=dev), torch.zeros(41, K, device=dev)
        for r in pool:
            d = rooms[r]
            off = place(d, d["full"][0])
            occ, free, f = merge(crop_full(d, off), vox)
            o += occ[0].sum((0, 1)); n += (occ+free)[0].sum((0, 1))
            m = occ[0] > 0
            u, z = F.normalize(f.movedim(0, -1)[m], dim=1), m.nonzero()[:, 2]
            hf.index_add_(0, z, u); pf.index_add_(0, labels(d, off, vox)[m], u)
        s.occ, s.feat = (o+1)/(n+2), F.normalize(hf, dim=1)
        s.known_class = pf.norm(dim=1) > 0
        s.known_class[IGNORED] = False
        s.proto = F.normalize(pf, dim=1)

    def name(s, f):
        return (F.normalize(f, dim=1)@s.proto.T).masked_fill(~s.known_class, -9).argmax(1)


def nearest(mask, aniso):
    """For every voxel, the index of the closest voxel in mask."""
    i = edt(~mask.cpu().numpy(), sampling=(1, 1, aniso), return_distances=False, return_indices=True)
    return tuple(torch.tensor(x, device=dev) for x in i)


@torch.no_grad()
def evaluate(names, L, ruler, starts=None):
    vox, out = ruler.vox, []
    for s in names:
        d = rooms[s]
        last = d["T"]-L-NEXT
        for st in (range(0, last+1, 10) if starts is None else [int(x*last) for x in starts]):
            fine, _, off = sample(d, st, L, a.voxel)
            occ, free, f = merge(crop(d, observe(d, st, st+L), off), vox)
            focc, ffree, tgt = merge(crop_full(d, off), vox)
            nocc, nfree, _ = merge(crop(d, observe(d, st+L, st+L+NEXT), off), vox)
            known = (occ+free)[0] > 0
            new = ((nocc+nfree)[0] > 0) & ~known & ((focc+ffree)[0] > 0)
            if new.sum() < 20 or not occ.any():
                continue
            with torch.autocast("cuda", torch.float16):
                o = net(inputs(fine, not a.no_dino)[None])[0].float()
            p, g = torch.sigmoid(o[:1]), o[1:1+K]
            if vox != a.voxel:                                                  # 10 cm prediction -> 20 cm blocks
                g = F.avg_pool3d((g*p)[None], 2)[0]/F.avg_pool3d(p[None], 2)[0].clamp(min=1e-6)
                p = F.max_pool3d(p[None], 2)[0]
            z = new.nonzero()[:, 2]
            r = {"room": s, "y": (focc[0][new] > 0).cpu().numpy(), "occ": {"model": p[0][new], "height": ruler.occ[z]}, "cos": {}, "name": {}}
            m = new & (focc[0] > 0)
            t = tgt.movedim(0, -1)[m]
            P = {"model": g.movedim(0, -1)[m], "height": ruler.feat[m.nonzero()[:, 2]], "true_feature": t}
            for k, an in (("near", 1), ("near_same_height", 50)):
                r["occ"][k] = occ[0][nearest(known, an)][new]
                P[k] = f[(slice(None), *nearest(occ[0] > 0, an))].movedim(0, -1)[m]
            r["occ"] = {k: v.cpu().numpy() for k, v in r["occ"].items()}
            lab = labels(d, off, vox)[m]
            r["obj"] = is_object[lab.cpu().numpy()]
            for k, v in P.items():
                r["cos"][k] = F.cosine_similarity(v, t).cpu().numpy() if len(t) else np.zeros(0)
                r["name"][k] = (ruler.name(v) == lab).cpu().numpy()
            out.append(r)
    return out


iou = lambda y, p: float((y & p).sum()/max((y | p).sum(), 1))
cat = lambda rs, *k: np.concatenate([r[k[0]] if len(k) == 1 else r[k[0]][k[1]] for r in rs])


def summary(rs, th):
    y, ob = cat(rs, "y"), cat(rs, "obj")
    e = {"cases": len(rs), "new_voxels": len(y), "object_voxels": int(ob.sum()), "occupied_frac": float(y.mean())}
    e["occ_iou"] = {k: iou(y, cat(rs, "occ", k) >= th.get(k, .5)) for k in rs[0]["occ"]}
    e["occ_auc"] = {k: float(roc_auc_score(y, cat(rs, "occ", k))) for k in rs[0]["occ"]}
    e["cos"] = {k: float(cat(rs, "cos", k).mean()) for k in rs[0]["cos"]}
    e["cos_objects"] = {k: float(cat(rs, "cos", k)[ob].mean()) if ob.any() else None for k in rs[0]["cos"]}
    e["name_objects"] = {k: float(cat(rs, "name", k)[ob].mean()) if ob.any() else None for k in rs[0]["name"]}
    return e


res = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "params": sum(p.numel() for p in net.parameters()),
       "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
       "uncommitted": bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()), "scores": [], "train": {}}
for vox in sorted({20, a.voxel}, reverse=True):
    ruler = Ruler(vox)
    v = evaluate(sp["val"], 5, ruler)                                           # thresholds from separate rooms
    th = {k: max(np.linspace(.05, .95, 19), key=lambda t: iou(cat(v, "y"), cat(v, "occ", k) >= t)) for k in ("model", "height")}
    for L in ((1, 5, 20) if vox == 20 else (5,)):
        for s in sp["test"]:
            rs = evaluate([s], L, ruler)
            if rs:
                res["scores"].append({"room": s, "frames_seen": L, "scored_at_cm": vox, **summary(rs, th)})
    res["train"][vox] = summary(evaluate(train[:30], 5, ruler, [.1, .5, .9]), th)
a.out.mkdir(parents=True, exist_ok=True)
tag = f"{a.voxel}cm_{'shape' if a.no_dino else 'dino'}{f'_con{a.contrast:g}_cos{a.cos:g}' if a.contrast else ''}{'_free' if a.free else ''}_r{a.rooms}_st{a.steps}_s{a.seed}"
(a.out/f"{tag}.json").write_text(json.dumps(res, indent=1))
torch.save(net.state_dict(), a.out/f"{tag}.pt")
print(f"DONE {tag} {time.time()-t0:.0f}s params {res['params']/1e6:.1f}M gpu {torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
