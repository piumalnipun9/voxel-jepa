"""Predict occupancy and DINO embedding of not-yet-seen voxels. Tested only on held-out rooms, against simple guesses."""
import sys, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as edt
from sklearn.metrics import roc_auc_score
ntrain, variant, steps, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); R = Path("/mnt/ravindu/rvk_HDD/Piumal_voxel_jepa/rscan"); t0 = time.time(); fold = ntrain
sp = json.load(open(R/"split.json")); test, val, pool = sp["test"], sp["val"], sp["train"]; ALL = test+val+pool
train = pool[:ntrain] if seed == 0 else [pool[i] for i in np.random.default_rng(seed).permutation(100)[:ntrain]]
NYU = "unlabeled wall floor cabinet bed chair sofa table door window bookshelf picture counter blinds desk shelves curtain dresser pillow mirror floormat clothes ceiling books refridgerator television paper towel showercurtain box whiteboard person nightstand toilet sink lamp bathtub bag otherstructure otherfurniture otherprop".split()
NAMES = {str(i): [n, "ignored" if i in (0, 38, 39, 40) else "structural" if i in (1, 2, 22) else "countable"] for i, n in enumerate(NYU)}
torch.manual_seed(seed); rng = np.random.default_rng(seed); G = (48, 48, 20); K = 64; NEXT = 20; dev = "cuda"
def load(s):
    z = np.load(R/"data"/f"{s}.npz"); d = {k: z[k] for k in z.files}; N = int(d["dim"].prod()); d["N"] = N; d["T"] = int(d["T"]); d["names"] = NAMES
    n = np.bincount(d["hk"], d["hn"], N); hk = torch.tensor(d["hk"], device=dev); hn = torch.tensor(d["hn"], device=dev).float(); d["hp"] = torch.tensor(d.pop("hs"), device=dev).float()
    d["tgt"] = torch.zeros(N, K, device=dev).index_add_(0, hk, d["hp"]*hn[:, None])/torch.tensor(n, device=dev).float().clamp(min=1)[:, None]
    d["occ"] = n >= 5; d["free"] = (np.bincount(d["fk"], minlength=N) > 0) & ~d["occ"]; return d
sc = {s: load(s) for s in ALL}; print("loaded", len(sc), f"{time.time()-t0:.0f}s", flush=True)
def observe(d, s, e):
    """What frames s..e-1 have shown: occupied, free, mean feature."""
    N = d["N"]; i = np.flatnonzero((d["hf"] >= s) & (d["hf"] < e)); n = np.bincount(d["hk"][i], d["hn"][i], N); occ = n >= 5
    fr = np.zeros(N, bool); fr[d["fk"][(d["ff"] >= s) & (d["ff"] < e)]] = True; j = torch.tensor(i, device=dev); kk = torch.tensor(d["hk"][i], device=dev)
    f = torch.zeros(N, K, device=dev).index_add_(0, kk, d["hp"][j]*torch.tensor(d["hn"][i], device=dev).float()[:, None])/torch.tensor(n, device=dev).float().clamp(min=1)[:, None]
    return occ, fr & ~occ, f*torch.tensor(occ, device=dev)[:, None]
def sample(d, s, L, aug, off=None):
    occ, fr, f = observe(d, s, s+L); known = occ | fr; new = (d["occ"] | d["free"]) & ~known; dim = tuple(d["dim"]); to = lambda a: torch.tensor(a, device=dev).float().view(*dim, 1)
    x = torch.cat([to(occ), to(fr), to(new), to(d["occ"]), f.view(*dim, K), d["tgt"].view(*dim, K)], -1)
    if off is None: off = [int(rng.integers(0, max(g-m, 0)+1)) for g, m in zip(G[:2], dim[:2])]
    y = torch.zeros(*G, x.shape[-1], device=dev); c = [min(g, m) for g, m in zip(G, dim)]; y[off[0]:off[0]+c[0], off[1]:off[1]+c[1], :c[2]] = x[:c[0], :c[1], :c[2]]
    if aug: y = torch.rot90(y, int(rng.integers(4)), (0, 1)); y = y.flip(0) if rng.random() < .5 else y
    return y.permute(3, 0, 1, 2), off
hz = torch.linspace(0, 1, G[2], device=dev).view(1, 1, 1, 1, -1)
def inp(y):
    occ, fr = y[:, :1], y[:, 1:2]; f = y[:, 4:4+K]*(variant != "geometry"); return torch.cat([occ, fr, hz.expand_as(occ), f], 1)
def blk(a, b): return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv3d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
class Net(nn.Module):
    def __init__(s, c=48):
        super().__init__(); s.a = blk(3+K, c); s.b = blk(c, 2*c); s.c = blk(2*c, 4*c); s.d = blk(4*c, 4*c); s.u2 = blk(8*c, 2*c); s.u1 = blk(4*c, c); s.u0 = blk(2*c, c); s.o = nn.Conv3d(c, 1+K, 1); s.dr = nn.Dropout3d(.1)
    def forward(s, x):
        P = lambda t: F.max_pool3d(t, 2, ceil_mode=True); U = lambda t, r: F.interpolate(t, r.shape[2:], mode="nearest")
        a = s.a(x); b = s.b(P(a)); c = s.c(P(b)); d = s.dr(s.d(P(c))); c = s.u2(torch.cat([U(d, c), c], 1)); b = s.u1(torch.cat([U(c, b), b], 1)); return s.o(s.u0(torch.cat([U(b, a), a], 1)))
net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps); sca = torch.amp.GradScaler()
def rs(d): L = int(rng.choice([1, 2, 5, 10, 20])); return int(rng.integers(0, d['T']-L-NEXT+1)), L
for it in range(steps):
    y = torch.stack([sample(d, *rs(d), True)[0] for d in (sc[train[int(rng.integers(len(train)))]] for _ in range(6))])
    with torch.autocast("cuda", torch.float16): o = net(inp(y))
    o = o.float(); new, occ = y[:, 2] > 0, y[:, 3]; m = new & (occ > 0); p, q = o[:, 1:].permute(0, 2, 3, 4, 1)[m], y[:, 4+K:].permute(0, 2, 3, 4, 1)[m]
    lo_ = F.binary_cross_entropy_with_logits(o[:, 0][new], occ[new]); lf = (1-F.cosine_similarity(p, q)).mean(); loss = lo_+lf+.1*F.smooth_l1_loss(p, q)
    opt.zero_grad(); sca.scale(loss).backward(); sca.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); sca.step(opt); sca.update(); sch.step()
    if it % 250 == 0 or it == steps-1: print(f"fold {fold} {variant} {it} occ {lo_.item():.3f} feat {lf.item():.3f} {time.time()-t0:.0f}s", flush=True)
net.eval()
# ---- simple guesses, always from the same 100-room pool
Z = G[2]; ho, hn_, hf_ = np.zeros(Z), np.zeros(Z), torch.zeros(Z, K, device=dev); proto = {}
for s in pool:
    d = sc[s]; z = np.arange(d["N"]) % d["dim"][2]; ok = z < Z; kn = (d["occ"] | d["free"]) & ok; ho += np.bincount(z[kn], d["occ"][kn], Z)[:Z]; hn_ += np.bincount(z[kn], minlength=Z)[:Z]
    i = np.flatnonzero(d["occ"] & ok); hf_.index_add_(0, torch.tensor(z[i], device=dev), F.normalize(d["tgt"][i], dim=1))
    for v in i:
        nm = d["names"].get(str(d["lab"][v]))
        if nm and nm[1] != "ignored": proto.setdefault(nm[0], []).append((s, v))
hp = (ho+1)/(hn_+2); hf_ = F.normalize(hf_, dim=1); cls = sorted(proto); PR = F.normalize(torch.stack([torch.stack([F.normalize(sc[s]["tgt"][v], dim=0) for s, v in proto[c]]).mean(0) for c in cls]), dim=1)
def nearest(mask, dim, aniso):
    if not mask.any(): return None
    return np.ravel_multi_index(edt(~mask.reshape(dim), sampling=(1, 1, aniso), return_distances=False, return_indices=True).reshape(3, -1), dim)
def evaluate(names, Ls, starts):
    rows = []
    for s in names:
        d = sc[s]; dim = tuple(d["dim"]); z = np.arange(d["N"]) % dim[2]
        for L in Ls:
            for st in (range(0, d['T']-L-NEXT+1, 10) if starts is None else [int(x*(d['T']-L-NEXT)) for x in starts]):
                occ, fr, f = observe(d, st, st+L); known = occ | fr; h = d["hk"][(d["hf"] >= st+L) & (d["hf"] < st+L+NEXT)]; g = d["fk"][(d["ff"] >= st+L) & (d["ff"] < st+L+NEXT)]
                nx = np.zeros(d["N"], bool); nx[h] = nx[g] = True; new = nx & ~known & (d["occ"] | d["free"]) & (z < Z); i = np.flatnonzero(new)
                if len(i) < 20 or not occ.any(): continue
                off = [int(rng.integers(0, max(a-b, 0)+1)) for a, b in zip(G[:2], dim[:2])]
                with torch.no_grad(), torch.autocast("cuda", torch.float16): o = net(inp(sample(d, st, L, False, off)[0][None]))[0].float()
                ix = np.unravel_index(i, dim); keep = (ix[0] < G[0]) & (ix[1] < G[1]); i = i[keep]; ix = [a[keep] for a in ix]; o = o[:, ix[0]+off[0], ix[1]+off[1], ix[2]].T
                r = {"room": s, "L": L, "y": d["occ"][i], "occ": {"model": torch.sigmoid(o[:, 0]).cpu().numpy(), "height": hp[z[i]]}, "cos": {}, "name": {}}
                for nm, an in (("near", 1), ("near_same_height", 50)): r["occ"][nm] = occ[nearest(known, dim, an)[i]].astype(float)
                m = d["occ"][i]; j = i[m]
                if len(j):
                    t = F.normalize(d["tgt"][j], dim=1); P = {"model": o[torch.tensor(m, device=dev), 1:], "average": tr_mean.expand(len(j), -1), "height": hf_[z[j]], "near": f[nearest(occ, dim, 1)[j]], "near_same_height": f[nearest(occ, dim, 50)[j]], "true_feature": d["tgt"][j]}
                    lab = [d["names"].get(str(v), ["", "ignored"]) for v in d["lab"][j]]; ob = np.array([a[1] == "countable" and a[0] in cls for a in lab])
                    r["obj"] = ob
                    for k, p in P.items(): p = F.normalize(p, dim=1); r["cos"][k] = (p*t).sum(1).cpu().numpy(); b = (p@PR.T).argmax(1).cpu().numpy(); r["name"][k] = np.array([cls[x] == a[0] for x, a in zip(b, lab)])[ob]
                rows.append(r)
    return rows
tr_mean = torch.cat([F.normalize(sc[s]["tgt"][torch.tensor(sc[s]["occ"], device=dev)], dim=1) for s in pool]).mean(0, keepdim=True)
tv = evaluate(val, [5], None); cat = lambda rs, a, b: np.concatenate([r[a][b] for r in rs if b in r[a]]); Yt = np.concatenate([r["y"] for r in tv])
iou = lambda y, p: float((y & p).sum()/max((y | p).sum(), 1)); th = {k: max(np.linspace(.05, .95, 19), key=lambda t: iou(Yt, cat(tv, "occ", k) >= t)) for k in ("model", "height")}
res = []
for s in test:
    for L in (1, 5, 20):
        rs_ = [r for r in evaluate([s], [L], None)]
        if not rs_: continue
        y = np.concatenate([r["y"] for r in rs_]); e = {"room": s, "frames_seen": L, "cases": len(rs_), "new_voxels": len(y), "occupied_frac": float(y.mean())}
        e["occ_iou"] = {k: iou(y, cat(rs_, "occ", k) >= th.get(k, .5)) for k in rs_[0]["occ"]}; e["occ_auc"] = {k: float(roc_auc_score(y, cat(rs_, "occ", k))) for k in rs_[0]["occ"]}
        c0 = rs_[0]["cos"]; ob = np.concatenate([r["obj"] for r in rs_ if "obj" in r]); e["object_voxels"] = int(ob.sum())
        e["cos"] = {k: float(cat(rs_, "cos", k).mean()) for k in c0}; e["cos_objects"] = {k: float(cat(rs_, "cos", k)[ob].mean()) if ob.any() else None for k in c0}; e["name_objects"] = {k: float(cat(rs_, "name", k).mean()) if ob.any() else None for k in c0}; res.append(e)
tm = evaluate(train[:30], [5], [.1, .5, .9]); res.append({"room": "TRAIN", "frames_seen": 5, "cos": {"model": float(cat(tm, "cos", "model").mean())}, "occ_iou": {"model": iou(np.concatenate([r["y"] for r in tm]), cat(tm, "occ", "model") >= th["model"])}})
(R/"results").mkdir(exist_ok=True); (R/"results"/f"{variant}_{ntrain}_s{seed}long.json").write_text(json.dumps(res, indent=1)); torch.save({"net": net.state_dict(), "th": th}, R/"results"/f"{variant}_{ntrain}_s{seed}long.pt")
print("DONE", fold, variant, f"{time.time()-t0:.0f}s params {sum(p.numel() for p in net.parameters())/1e6:.1f}M gpu {torch.cuda.max_memory_allocated()/2**30:.1f}GiB"); print(json.dumps(res[-1]))
