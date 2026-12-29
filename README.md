# voxel-jepa

Can a robot predict the parts of a room it has not seen yet? RGB-D frames are lifted into voxels that carry DINOv2
features. From the voxels seen so far, a small 3D U-Net predicts, for voxels that come into view next, whether they
are occupied and what their feature will be. Nothing is masked by hand: what is hidden is simply what has not been seen.

The targets are fixed DINO features, so this is not yet a full JEPA with its own learned target encoder.

## Layout

| Path | Contents |
|---|---|
| `voxel_jepa/prep_3rscan.py` | 3RScan scans to per-frame voxel observations |
| `voxel_jepa/train.py` | training and scoring |
| `voxel_jepa/summarize.py` | averages over test rooms, with uncertainty |
| `splits/3rscan.json` | 100 training, 10 threshold and 30 test rooms; one scan per room |
| `results/` | score files |
| `archive/` | the exact scripts behind the 20 cm results (they contain fixed server paths) |

Not in git: 3RScan data, processed voxels and trained models. 3RScan has its own terms of use.

## Run

```bash
python voxel_jepa/prep_3rscan.py --scans 3RSCAN_DIR --split splits/3rscan.json --pca pca.pt --out data/3rscan_10cm --voxel 0.10
python voxel_jepa/train.py --data data/3rscan_10cm --out runs/10cm --voxel 10 --rooms 100 --steps 4000 --seed 0
python voxel_jepa/summarize.py runs/10cm
```

`pca.pt` (768 to 64 numbers) comes from `archive/3rscan_20cm/prep3r.py pca`, fitted on training rooms only.

## Results so far (20 cm, 30 unseen 3RScan rooms, 5 frames seen, next 20 predicted)

| Training rooms | Occupancy IoU | Feature cosine | Objects named correctly |
|---|---|---|---|
| Best simple guess | 0.47 | 0.35 | 22% |
| 6 | 0.52 | 0.34 | 15% |
| 25 | 0.55 | 0.44 | 16% |
| 50 | 0.55 | 0.47 | 16% |
| 100 | 0.56 | 0.49 | 17% |
| 100, 4x longer training | 0.57 | 0.50 | 21% |

Rows 6 to 100 average two runs; the last row is one run. True features name 63% correctly.
Limits: still rooms, handheld scans, no robot navigation test yet.

## 10 cm against 20 cm

100 training rooms, 4,000 steps, two runs each, same 6.4 x 6.4 x 3.2 m area, all scored on the same 20 cm blocks
(29 unseen rooms with at least 50 object voxels, 5 frames seen). The numbers differ slightly from the table above
because the area and the depth sampling changed.

| Model | Occupancy IoU | Feature cosine | Objects named correctly |
|---|---|---|---|
| Best simple guess | 0.488 | 0.341 | 22.0% |
| 20 cm | 0.582 | 0.498 | 20.1% |
| 10 cm | 0.593 | 0.499 | 19.8% |

10 cm is slightly better at occupancy (+0.012, 95% range 0.006 to 0.018) and no different on features or names.
Coarse voxels are therefore not the reason naming is weak.

## Do predicted embeddings tell objects apart?

`voxel_jepa/embedding_map.py` measures it and `voxel_jepa/make_viewer.py` builds an offline 3D viewer (`runs/map/viewer.html`).
29 unseen rooms, true occupancy given, mean of two models:

| | Real DINO | Predicted | Copy nearest seen voxel |
|---|---|---|---|
| Same object against other kinds (AUC, 0.5 = chance) | 0.89 | 0.71 | 0.80 |
| Same, only pairs 0.2 to 1 m apart | 0.82 | 0.58 | 0.62 |
| Similarity between different kinds of object | 0.15 | 0.48 | 0.40 |
| Object recognised among all objects in its room (chance 11%) | - | 36% | 49% |
| Objects recovered by grouping, walls removed (touching alone: 156 of 366) | 195 | 156 | 152 |

Predictions follow height and region and blend neighbouring objects.
