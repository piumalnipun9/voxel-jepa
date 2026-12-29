"""Turn map_*.npz into one offline HTML file with linked 3D views.

    python voxel_jepa/make_viewer.py runs/map viewer.html
"""
import base64, colorsys, json, sys
from pathlib import Path

import numpy as np

NYU = ("unlabeled wall floor cabinet bed chair sofa table door window bookshelf picture counter blinds desk shelves curtain dresser pillow mirror "
       "floormat clothes ceiling books refridgerator television paper towel showercurtain box whiteboard person nightstand toilet sink lamp bathtub "
       "bag otherstructure otherfurniture otherprop").split()
b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()


def palette(ids):
    """A clearly different colour per id, grey for -1."""
    u = {v: i for i, v in enumerate(sorted(set(ids.tolist())-{-1}, key=lambda v: -(ids == v).sum()))}
    c = {v: [int(255*x) for x in colorsys.hsv_to_rgb((i*.618034) % 1, .55+.4*(i % 2), .95-.25*(i % 3)/2)] for v, i in u.items()}
    return np.array([c.get(v, [90, 90, 90]) for v in ids.tolist()], np.uint8)


def embedding_colours(dino, *others):
    """Three main directions of the room's real DINO become red, green, blue; the same recipe colours the prediction."""
    mu = dino.mean(0)
    B = np.linalg.svd(dino-mu, full_matrices=False)[2][:3].T
    lo, hi = np.percentile((dino-mu)@B, [2, 98], axis=0)
    return [(np.clip(((x-mu)@B-lo)/(hi-lo), 0, 1)*255).astype(np.uint8) for x in (dino, *others)]


rooms = []
for f in sorted(Path(sys.argv[1]).glob("map_*.npz")):
    z = np.load(f)
    dino, pred = z["dino"].astype(np.float32), z["predicted"].astype(np.float32)
    cd, cp = embedding_colours(dino, pred)
    obj = np.where(np.isin(z["cls"], [0]), -1, z["obj"])
    rooms.append({"name": f.stem[4:], "n": len(dino), "xyz": b64(z["xyz"].astype(np.uint8)), "cls": b64(z["cls"].astype(np.uint8)), "obj": b64(z["obj"].astype(np.int16)),
                  "col": {"camera": b64(z["rgb"]), "objects": b64(palette(obj)), "dino": b64(cd), "pred": b64(cp), "gdino": b64(palette(z["group_dino"])), "gpred": b64(palette(z["group_predicted"]))},
                  "emb": {"dino": b64(np.round(dino*127*2).clip(-127, 127).astype(np.int8)), "pred": b64(np.round(pred*127*2).clip(-127, 127).astype(np.int8))}})
html = (Path(__file__).with_name("viewer_template.html")).read_text().replace("/*DATA*/", "const ROOMS="+json.dumps(rooms)+",NYU="+json.dumps(NYU)+";")
Path(sys.argv[2]).write_text(html)
print("wrote", sys.argv[2], f"{len(html)/1e6:.1f} MB", [(r["name"], r["n"]) for r in rooms])
