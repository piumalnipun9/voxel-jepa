"""Average scores over test rooms, against the best simple guess, with 95% ranges over rooms.

    python voxel_jepa/summarize.py results/3rscan_10cm [frames_seen]
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

folder, L = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 5
METRICS = {"IoU": "occ_iou", "AUC": "occ_auc", "cos": "cos", "cos_obj": "cos_objects", "name": "name_objects"}
rng = np.random.default_rng(0)


def ci(d):
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}] {(d > 0).sum()}/{len(d)}"


groups = defaultdict(list)
for f in sorted(folder.glob("*.json")):
    r = json.loads(f.read_text())
    groups[f.stem.rsplit("_s", 1)[0]].append(r)
for cm in (20, 10):
    table = {}
    for name, runs in groups.items():
        rows = [{x["room"]: x for x in r["scores"] if x["scored_at_cm"] == cm and x["frames_seen"] == L and x["object_voxels"] >= 50} for r in runs]
        if rows[0]:
            table[name] = rows, [r["train"][str(cm)] for r in runs]
    if not table:
        continue
    rooms = sorted(set.intersection(*(set(r) for rows, _ in table.values() for r in rows)))
    col = lambda rows, m, k: np.mean([[r[x][METRICS[m]][k] for x in rooms] for r in rows], 0)
    print(f"\n=== scored on {cm} cm voxels, {L} frames seen, {len(rooms)} rooms")
    ref = next(iter(table.values()))[0]
    best = {}
    for m in METRICS:
        c = {k: col(ref, m, k).mean() for k in ref[0][rooms[0]][METRICS[m]] if k != "model"}
        best[m] = max((k for k in c if k != "true_feature"), key=c.get)
        print(f"  {m:8s}" + "  ".join(f"{k} {v:.3f}" for k, v in c.items()))
    for name, (rows, tr) in table.items():
        print(f"{name} ({len(rows)} runs)")
        for m in METRICS:
            v = col(rows, m, "model")
            print(f"  {m:8s}{v.mean():.3f}  vs {best[m]} {ci(v-col(rows, m, best[m]))}  training rooms {np.mean([t[METRICS[m]]['model'] for t in tr]):.3f}")
    names = list(table)
    for i, x in enumerate(names):
        for y in names[i+1:]:
            print(f"{x} minus {y}: " + "; ".join(f"{m} {ci(col(table[x][0], m, 'model')-col(table[y][0], m, 'model'))}" for m in METRICS))
