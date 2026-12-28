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
net.load_state_dict(torch.load(R/"results"/f"full_{ntrain}_s{sys.argv[5]}.pt", weights_only=False)["net"])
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

from collections import Counter
fr = torch.tensor([len(proto[c]) for c in cls], device=dev).float(); countable = torch.tensor([NAMES[str(NYU.index(c))][1] == "countable" for c in cls], device=dev)
acc = {k: [] for k in ("top1","top3","top1_objects_only","top3_objects_only","copy_top1","copy_objects_only","true_top1","true_objects_only")}; pc_, tc_ = Counter(), Counter()
for s in test:
    d = sc[s]; dim = tuple(d["dim"]); z = np.arange(d["N"]) % dim[2]; a = {k: [] for k in acc}
    for st in range(0, d["T"]-24, 10):
        occ, f_, f = observe(d, st, st+5); kn = occ | f_; h = d["hk"][(d["hf"] >= st+5) & (d["hf"] < st+25)]; nx = np.zeros(d["N"], bool); nx[h] = True; j = np.flatnonzero(nx & ~kn & d["occ"] & (z < Z))
        ix = np.unravel_index(j, dim); keep = (ix[0] < G[0]) & (ix[1] < G[1]) & np.array([NAMES[str(v)][1] == "countable" and NYU[v] in cls for v in d["lab"][j]], bool); j = j[keep]
        if not len(j) or not occ.any(): continue
        ix = np.unravel_index(j, dim)
        with torch.no_grad(), torch.autocast("cuda", torch.float16): o = net(inp(sample(d, st, 5, False, [0, 0])[0][None]))[0].float()
        t = torch.tensor([cls.index(NYU[v]) for v in d["lab"][j]], device=dev); S = lambda p: F.normalize(p, dim=1)@PR.T; M = ~countable*-9.
        q = S(o[1:, ix[0], ix[1], ix[2]].T); c = S(f[nearest(occ, dim, 50)[j]]); g = S(d["tgt"][j]); hit = lambda q, k: (q.topk(k, 1).indices == t[:, None]).any(1).float().cpu()
        for n, v in (("top1",hit(q,1)),("top3",hit(q,3)),("top1_objects_only",hit(q+M,1)),("top3_objects_only",hit(q+M,3)),("copy_top1",hit(c,1)),("copy_objects_only",hit(c+M,1)),("true_top1",hit(g,1)),("true_objects_only",hit(g+M,1))): a[n].append(v)
        pc_.update(cls[x] for x in q.argmax(1).tolist()); tc_.update(cls[x] for x in t.tolist())
    if a["top1"] and sum(map(len, a["top1"])) >= 50: [acc[k].append(torch.cat(a[k]).mean().item()) for k in acc]
print(sys.argv[5], "rooms", len(acc["top1"]), {k: round(float(np.mean(v)), 3) for k, v in acc.items()}); print("predicted:", pc_.most_common(9)); print("true:", tc_.most_common(9))
