import json,glob,re,sys,numpy as np
D=sys.argv[1]; rng=np.random.default_rng(0); L=int(sys.argv[2]) if len(sys.argv)>2 else 5
M={"IoU":"occ_iou","AUC":"occ_auc","cos":"cos","cos_obj":"cos_objects","name":"name_objects"}
runs={}
for f in glob.glob(D+"/*.json"):
    v,n,s=re.match(r"(.+)_(\d+)_s(\w+)\.json",f.split("/")[-1]).groups(); r=json.load(open(f)); runs[(v,int(n),s)]=({x["room"]:x for x in r[:-1] if x["frames_seen"]==L and x["object_voxels"]>=50},r[-1])
def col(r,m,k): return np.array([r[x][M[m]][k] for x in sorted(r)],float)
any_=next(iter(runs.values()))[0]; print("rooms",len(any_),"new voxels",sum(x["new_voxels"] for x in any_.values()),"object voxels",sum(x["object_voxels"] for x in any_.values()))
print("SIMPLE  "+"  ".join(f"{m}: "+" ".join(f"{k}={col(any_,m,k).mean():.3f}" for k in any_[next(iter(any_))][M[m]] if k!="model") for m in M))
for key in sorted(runs,key=lambda k:(k[0],k[2],k[1])):
    r,t=runs[key]; o=[]
    for m in M:
        a=col(r,m,"model"); B={k:col(r,m,k) for k in r[next(iter(r))][M[m]] if k not in("model","true_feature","average")}; b=max(B,key=lambda k:B[k].mean()); d=a-B[b]; bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
        o.append(f"{m} {a.mean():.3f} (vs {b} {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] {int((d>0).sum())}/{len(d)})")
    print(f"{key[0]:9s}{key[1]:4d} s{key[2]} | "+" | ".join(o)+f" | train cos {t['cos']['model']:.3f} IoU {t['occ_iou']['model']:.3f}")
