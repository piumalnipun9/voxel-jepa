"""Per-frame 20 cm voxel observations (hits + DINO sums, free space) for one Replica room."""
import sys, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/ravindu/Piumal/sgn-unified")
from evaluation.replica_gt import load_replica_gt
from transformers import AutoModel
scene, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
D = Path("/home/ravindu/dataset/Replica"); S = D/"nice_slam/Replica"/scene.replace("_", ""); V = .2; px = 8
cam = json.loads((S.parent/"cam_params.json").read_text())["camera"]; w, h = int(cam["w"]), int(cam["h"])
T = np.loadtxt(S/"traj.txt").reshape(-1, 4, 4)[::10]
vv, uu = np.mgrid[px//2:h:px, px//2:w:px]; ray = np.stack([(uu-cam["cx"])/cam["fx"], (vv-cam["cy"])/cam["fy"], np.ones_like(uu)], -1)
def load(i):
    z = cv2.imread(str(S/f"results/depth{i*10:06d}.png"), -1)[vv, uu]/cam["scale"]; ok = (z > .1) & (z < 6)
    R, t = T[i][:3, :3], T[i][:3, 3]; r, zz = ray[ok]@R.T, z[ok]
    k = np.arange(.1, 6, .1)[None]; m = k < zz[:, None]-.2; a, b = np.nonzero(m)
    return cv2.imread(str(S/f"results/frame{i*10:06d}.jpg"))[..., ::-1].copy(), ok, r*zz[:, None]+t, r[a]*k[0, b][:, None]+t
with ThreadPoolExecutor(6) as ex: data = list(ex.map(load, range(len(T))))
allp = np.concatenate([d[2] for d in data]); lo = np.percentile(allp, .1, 0); lo = lo-np.array([V, V, V/2]); dim = np.ceil((np.percentile(allp, 99.9, 0)-lo)/V).astype(int)+1
def key(p):
    g = np.floor((p-lo)/V).astype(int); ok = ((g >= 0) & (g < dim)).all(1); return g[:, 0]*dim[1]*dim[2]+g[:, 1]*dim[2]+g[:, 2], ok
m = AutoModel.from_pretrained("facebook/dinov2-with-registers-base", dtype=torch.float16, local_files_only=True).cuda().eval()
mean, std = (torch.tensor(x).cuda().view(1, 3, 1, 1) for x in ([.485, .456, .406], [.229, .224, .225]))
grid = torch.tensor(np.stack([(uu+.5)/w*2-1, (vv+.5)/h*2-1], -1), dtype=torch.float32).cuda()[None]; H, W = h//14*14, w//14*14
hf, hk, hn, hs, ff, fk = [], [], [], [], [], []
with torch.no_grad():
    for i, (rgb, ok, p, fr) in enumerate(data):
        x = torch.tensor(rgb).cuda().permute(2, 0, 1)[None].float()/255
        f = F.normalize(m(((F.interpolate(x, (H, W), mode="bilinear", antialias=True)-mean)/std).half()).last_hidden_state[:, 5:].float(), dim=-1)
        f = F.grid_sample(f.transpose(1, 2).reshape(1, 768, H//14, W//14), grid, align_corners=False)[0].permute(1, 2, 0)[torch.tensor(ok).cuda()]
        k, good = key(p); u, iv = np.unique(k[good], return_inverse=True); iv = torch.tensor(iv.reshape(-1)).cuda()
        s = torch.zeros(len(u), 768).cuda().index_add_(0, iv, f[torch.tensor(good).cuda()]); n = torch.bincount(iv, minlength=len(u))
        hf.append(np.full(len(u), i)); hk.append(u); hn.append(n.cpu().numpy()); hs.append((s/n[:, None]).half().cpu().numpy())
        k, good = key(fr); u = np.unique(k[good]); ff.append(np.full(len(u), i)); fk.append(u)
gt = load_replica_gt(D/"extracted"/scene); k, good = key(gt.xyz); k, o = k[good], gt.object_id[good]
pairs, cnt = np.unique(np.stack([k, o], 1), axis=0, return_counts=True); order = np.argsort(cnt); lab = np.full(dim.prod(), -1); lab[pairs[order, 0]] = pairs[order, 1]
names = {str(i): [v["class"], v["kind"]] for i, v in gt.objects.items()}
np.savez(out/f"{scene}.npz", dim=dim, lo=lo, hf=np.concatenate(hf), hk=np.concatenate(hk), hn=np.concatenate(hn), hs=np.concatenate(hs), ff=np.concatenate(ff), fk=np.concatenate(fk), lab=lab, names=json.dumps(names), poses=T)
print(scene, "dim", dim, "frames", len(T), "hits/frame", len(np.concatenate(hk))//len(T), "free/frame", len(np.concatenate(fk))//len(T), f"{time.time()-t0:.0f}s", flush=True)
