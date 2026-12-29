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

## Stage B: contrastive loss and free-space output

Two runs each, 100 training rooms, 10 cm, tested on unseen rooms. `--contrast 1 --cos 1` was chosen over `--cos 0.1` on the
10 threshold rooms, where the two were nearly tied.

| | Plain | + contrastive | + free space | Copy nearest | Real DINO |
|---|---|---|---|---|---|
| Same object against other kinds (AUC) | 0.71 | 0.73 | 0.73 | 0.80 | 0.89 |
| Object recognised in its room (chance 11%) | 36% | 59% | 60% | 49% | - |
| Kind of object recognised in its room | 52% | 76% | 76% | 62% | - |
| Voxels of objects named correctly | 19.8% | 25.4% | 24.6% | 22.0% | 61% |
| Occupancy IoU | 0.593 | 0.587 | 0.585 | 0.409 | - |

Copy nearest: occupancy from the nearest known voxel; naming from the nearest filled voxel of similar height.

Free space (`voxel_jepa/free_space.py`, 30 rooms): clearance error 7.6 cm, against 8.7 cm for the typical value at that height.
"Does the Go2 fit" AUC 0.72, against 0.62 from the predicted occupancy, 0.54 from the map seen so far and 0.51 from height.
Free embeddings have mean similarity 0.77, so they are not constant.
Limit: clearance is only scored where the scan can confirm it, about half of the free voxels, mostly those close to obstacles.
This also makes the "map seen so far" clearance look worse than it is.
