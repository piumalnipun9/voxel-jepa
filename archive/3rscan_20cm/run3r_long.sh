#!/bin/bash
cd /mnt/ravindu/rvk_HDD/Piumal_voxel_jepa; export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4
until grep -q ALLDONE rscan/logs/driver.log; do sleep 10; done
for n in 100 25; do nice -n 10 ~/miniconda3/envs/scene_graph/bin/python -u train3r_long.py $n full 8000 0 > rscan/logs/full_${n}_s0long.log 2>&1 || echo "FAILED $n"; done
echo LONGDONE
