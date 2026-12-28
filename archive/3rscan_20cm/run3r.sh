#!/bin/bash
# one job at a time on GPU 2; args: rooms variant steps seed
cd /mnt/ravindu/rvk_HDD/Piumal_voxel_jepa; export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4
while read -r n v st sd; do nice -n 10 ~/miniconda3/envs/scene_graph/bin/python -u train3r.py $n $v $st $sd > rscan/logs/${v}_${n}_s${sd}.log 2>&1 || echo "FAILED $n $v $sd"; done <<'J'
100 full 2000 0
25 full 2000 0
6 full 2000 0
50 full 2000 0
100 geometry 2000 0
25 geometry 2000 0
25 full 2000 1
50 full 2000 1
100 full 2000 1
6 full 2000 1
J
echo ALLDONE
