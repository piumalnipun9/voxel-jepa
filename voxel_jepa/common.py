"""Voxel observations and the predictor, shared by training and analysis."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as edt

G, K, NEXT, MIN_HITS, dev = (64, 64, 32), 64, 20, 5, "cuda"      # G: area in 10 cm voxels; K: feature size
NYU = ("unlabeled wall floor cabinet bed chair sofa table door window bookshelf picture counter blinds desk shelves curtain dresser pillow mirror "
       "floormat clothes ceiling books refridgerator television paper towel showercurtain box whiteboard person nightstand toilet sink lamp bathtub "
       "bag otherstructure otherfurniture otherprop").split()
IGNORED, STRUCT = [0, 38, 39, 40], [1, 2, 22]
is_object = np.array([i not in IGNORED+STRUCT for i in range(41)])


# ---------------------------------------------------------------- data
def load(folder, s):
    z = np.load(Path(folder)/f"{s}.npz")
    d = {"dim": tuple(int(x) for x in z["dim"]), "T": int(z["T"])}
    N = d["N"] = int(np.prod(d["dim"]))
    for k, f in (("hits", "hf"), ("free", "ff")):                               # frame i owns rows ptr[i]:ptr[i+1]
        d[k+"_ptr"] = np.searchsorted(z[f], np.arange(d["T"]+1))
    d["hk"], d["hn"], d["fk"] = (torch.tensor(z[k], device=dev) for k in ("hk", "hn", "fk"))
    d["hs"] = torch.tensor(z["hs"], device=dev)
    lab = np.zeros((N, 41), np.int32)
    v = z["votes"]
    np.add.at(lab, (v[:, 0], v[:, 1]), v[:, 3])
    d["votes"] = torch.tensor(np.minimum(lab, 32000).astype(np.int16))               # voxel x class, on the CPU
    o = observe(d, 0, d["T"])
    d["full"] = o[:2].clone(), (o[2:]/o[:1].clamp(min=1)).half()                # compact: mean features at half precision
    return d


def observe(d, s, e):
    """Frames s..e-1 at 10 cm: channel 0 hits, 1 seen empty, 2.. hit-weighted feature sum. Shape (2+K, N)."""
    (i, j), (p, q) = d["hits_ptr"][[s, e]], d["free_ptr"][[s, e]]
    k, n = d["hk"][i:j].long(), d["hn"][i:j].float()
    o = torch.zeros(d["N"], 2+K, device=dev)
    o[:, 0].index_add_(0, k, n)
    o[d["fk"][p:q].long(), 1] = 1
    o[:, 2:].index_add_(0, k, d["hs"][i:j].float()*n[:, None])
    o[o[:, 0] < MIN_HITS, 2:] = 0
    o[:, 0] *= o[:, 0] >= MIN_HITS
    return o.T


def crop(d, x, off):
    """Cut the G-sized area starting at off (may be negative) out of a (C, N) room grid."""
    x = x.reshape(-1, *d["dim"])
    y = torch.zeros(x.shape[0], *G, device=dev)
    lo = [max(o, 0) for o in off]
    hi = [min(o+g, n) for o, g, n in zip(off, G, d["dim"])]
    dst = tuple(slice(l-o, h-o) for l, h, o in zip(lo, hi, off))
    y[(slice(None), *dst)] = x[(slice(None), *(slice(l, h) for l, h in zip(lo, hi)))]
    return y


# Free-space values for a Go2-sized robot, from the finished scan. Voxel 0 is the floor (10 cm voxels).
CAP, RADIUS, BODY = 1.0, .3, slice(2, 5)                         # metres; body: about 15 to 45 cm above the floor


def nav_from(occ, known):
    """(X, Y, Z) boolean grids -> clearance, valid, fits, valid. Values that unseen space could change are not valid."""
    pad = lambda x, v: np.pad(x, 1, constant_values=v)
    obst, unk = occ.copy(), ~known
    obst[..., :2] = False                                        # floor and its noise are not obstacles
    unk[..., :2] = False
    dist = lambda m: edt(~m)[1:-1, 1:-1, 1:-1]*.1 if m.any() else np.full(occ.shape, 9.)
    d_o, d_u = dist(pad(obst, False)), dist(pad(unk, True))
    flat = lambda m, v: edt(~np.pad(m, 1, constant_values=v))[1:-1, 1:-1]*.1 if (m.any() or v) else np.full(m.shape, 9.)
    hit, unsure = flat(obst[..., BODY].any(-1), False) < RADIUS, flat(unk[..., BODY].any(-1), True) < RADIUS
    floor = occ[..., :2].any(-1)
    fits, fits_ok = ~hit & floor, hit | (~unsure & floor)
    up = lambda x: np.repeat(x[..., None], occ.shape[2], 2)
    low = np.zeros(occ.shape, bool)
    low[..., :BODY.stop] = True                                  # "fits" is asked only near the floor
    return np.minimum(d_o, CAP), (d_o <= d_u) | (np.minimum(d_o, d_u) >= CAP), up(fits), up(fits_ok) & low


def add_nav(d):
    n, fr = (x.reshape(d["dim"]).cpu().numpy() > 0 for x in d["full"][0])
    d["nav"] = torch.tensor(np.stack([x.astype(np.float16).ravel() for x in nav_from(n, n | fr)]), device=dev)


def crop_full(d, off):
    y, f = (crop(d, x, off) for x in d["full"])
    return torch.cat([y, f*y[:1]])


def merge(y, vox):
    """(C, G) sums -> occupied, seen empty, mean feature, at the wanted voxel size."""
    if vox == 20:
        y = torch.cat([F.max_pool3d(y[None, 1:2], 2)[0], F.avg_pool3d(torch.cat([y[:1], y[2:]])[None], 2)[0]*8])
        free, n, f = y[:1], y[1:2], y[2:]
    else:
        n, free, f = y[:1], y[1:2], y[2:]
    occ = (n > 0).float()
    return occ, free*(1-occ), f/n.clamp(min=1)


def place(d, o, rng=None):
    """Area around what has been seen so far; even offsets keep 20 cm blocks aligned."""
    seen = (o[0] > 0).reshape(d["dim"]).nonzero().float()
    c = seen.mean(0).cpu().numpy() if len(seen) else np.array(d["dim"])/2
    off = [int(c[i]-G[i]/2) for i in (0, 1)]
    for i in (0, 1):                                                            # keep the room inside if it fits
        lo, hi = sorted((0, d["dim"][i]-G[i]))
        off[i] = int(np.clip(off[i], lo, hi)) + (int(rng.integers(-8, 9)) if rng is not None else 0)
    return [o//2*2 for o in off]+[0]


def sample(d, s, L, vox, rng=None):
    now = observe(d, s, s+L)
    off = place(d, now, rng)
    return merge(crop(d, now, off), vox), merge(crop_full(d, off), vox), off


# ---------------------------------------------------------------- model
def blk(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv3d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())


class Net(nn.Module):
    """3D U-Net. One more level at 10 cm, so both sizes look equally far in metres."""
    def __init__(s, levels, free=False, c=48):
        super().__init__()
        w = [c, 2*c, 4*c, 4*c, 4*c][:levels+1]
        s.down = nn.ModuleList([blk(3+K, w[0])]+[blk(i, o) for i, o in zip(w, w[1:])])
        s.up = nn.ModuleList([blk(lower+skip, out) for lower, skip, out in s.plan(w)])
        s.out, s.drop = nn.Conv3d(c, 1+K, 1), nn.Dropout3d(.1)
        if free:                                                 # 16-d free-space embedding -> clearance, robot fits
            s.free_emb, s.free_out = nn.Conv3d(c, 16, 1), nn.Conv3d(16, 2, 1)

    @staticmethod
    def plan(w):
        x, p = w[-1], []
        for i in range(len(w)-2, -1, -1):
            o = w[max(i-1, 0)] if i else w[0]
            p.append((x, w[i], o)); x = o
        return p

    def forward(s, x):
        sk = []
        for i, b in enumerate(s.down):
            x = b(x if i == 0 else F.max_pool3d(x, 2))
            sk.append(x)
        x = s.drop(sk.pop())
        for b in s.up:
            k = sk.pop()
            x = b(torch.cat([F.interpolate(x, k.shape[2:], mode="nearest"), k], 1))
        if not hasattr(s, "free_emb"):
            return s.out(x)                                      # occupied, DINO embedding
        e = s.free_emb(x)
        return torch.cat([s.out(x), s.free_out(F.gelu(e)), e], 1)


def inputs(now, dino=True):
    occ, free, f = now
    h = torch.linspace(0, 1, occ.shape[-1], device=dev).expand_as(occ)
    return torch.cat([occ, free, h, f*dino])
