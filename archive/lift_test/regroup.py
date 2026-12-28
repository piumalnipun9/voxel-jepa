import sys,warnings,json; warnings.filterwarnings("ignore")
import numpy as np; sys.path.insert(0,sys.argv[1])
from collections import Counter
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from sklearn.cluster import AgglomerativeClustering as AC
info=json.load(open("/home/ravindu/dataset/Replica/extracted/room_0/habitat/info_semantic.json"))
STR={"wall","floor","ceiling"};BAD={"undefined","anonymize-text","anonymize_text","anonymize_picture","anonymize-picture"}
name={o["id"]:o["class_name"] for o in info["objects"] if o.get("class_id",-1)>=0 and o["class_name"] not in BAD}
size,feat,mode=sys.argv[2:5]
z=np.load(f"lift/room_0_{size}cm.npz");q,lab=z["ijk"],z["gt_object"];f=z[feat].astype(np.float32)
X=f-f.mean(0);X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-9
obj=np.array([l in name and name[l] not in STR for l in lab])
if mode=="nostruct":
    k=~np.array([name.get(l) in STR for l in lab]);q,lab,X,obj=q[k],lab[k],X[k],obj[k]
os_=[o for o in np.unique(lab[obj]) if (lab==o).sum()>=3]
if mode=="all":
    cl=[name[o] for o in os_];mu=np.stack([X[lab==o].mean(0) for o in os_]);mu/=np.linalg.norm(mu,axis=1,keepdims=True);c=Counter(cl);ok=t=0
    for i,ci in enumerate(cl):
        if c[ci]<2:continue
        cs=sorted(c);s=[]
        for cc in cs:
            m=mu[[j for j in range(len(cl)) if cl[j]==cc and j!=i]].mean(0);s.append(mu[i]@m/np.linalg.norm(m))
        t+=1;ok+=cs[int(np.argmax(s))]==ci
    print(size,feat,"NAME",ok,t,"most common class",c.most_common(3))
e=cKDTree(q).query_pairs(1.75,output_type="ndarray");n=len(q);con=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),(n,n));con=con+con.T
D=AC(None,metric="cosine",linkage="average",connectivity=con,distance_threshold=0,compute_full_tree=True).fit(X)
from scipy.cluster.hierarchy import fcluster
for th in (.05,.08,.1,.12,.15,.18,.2,.25,.3,.35):
    # cut: keep merges below th (distances can be slightly non-monotone, so use max over the subtree)
    if th==.05:
        d=np.maximum(D.distances_,0).copy()
        for i,(a,b) in enumerate(D.children_):
            for y in (a,b):
                if y>=n:d[i]=max(d[i],d[y-n])
        p0=np.arange(2*n-1)
    p=p0.copy()
    for i,(a,b) in enumerate(D.children_):
        if d[i]<=th:p[a]=p[b]=n+i
    for i in range(2*n-2,-1,-1):p[i]=p[p[i]] if p[i]!=i else i
    g=p[:n];iou=[]
    for o in os_:
        s=lab==o;gs,nn=np.unique(g[s],return_counts=True);iou.append(max(x/((g==y).sum()+s.sum()-x) for y,x in zip(gs,nn)))
    iou=np.array(iou);big=np.array([(lab==o).sum()*(int(size)/100)**2>.25 for o in os_])
    print(size,feat,mode,th,"groups",len(set(g)),"found",(iou>.5).sum(),"/",len(iou),"big",(iou[big]>.5).sum(),"/",big.sum(),"mIoU %.2f"%iou.mean())
