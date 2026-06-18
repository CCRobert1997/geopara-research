#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
echo "[phase2] waiting for rank-sweep training..."
until grep -q RANK_SWEEP_TRAIN_DONE _rank_sweep_train.log 2>/dev/null; do sleep 20; done
echo "[phase2] rank-sweep training done $(date +%H:%M:%S)"
echo "[phase2] === E-rank captured-energy sweep (CPU) ==="; $PY e_rank_sweep.py 2>&1 | tail -20
echo "[phase2] === HQ decisive grids (rank 8 & 16, compressed) ==="
$PY merge_hq_3concept.py --rank 8  --rp 8  2>&1 | grep saved
$PY merge_hq_3concept.py --rank 16 --rp 16 2>&1 | grep saved
$PY merge_hq_3concept.py --rank 16 --rp 24 2>&1 | grep saved
echo "[phase2] === P-1 C1 training pilot (dog rank4): vanilla & geo × 3 seeds ==="
mkdir -p ../results/p1
for S in 0 1 2; do
  $PY train_p1.py ../data/dog dog vanilla ../results/p1/dog_vanilla_s${S}.csv --rank 4 --steps 600 --lr 1e-4 --seed $S 2>&1 | tail -1
  $PY train_p1.py ../data/dog dog geo     ../results/p1/dog_geo_s${S}.csv     --rank 4 --steps 600 --lr 1e-4 --seed $S 2>&1 | tail -1
done
echo "PHASE2_DONE $(date +%H:%M:%S)"
