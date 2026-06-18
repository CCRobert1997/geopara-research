#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
for R in 8 16; do
  for C in dog:dog sunglasses:sunglasses backpack:backpack; do
    name=${C%%:*}; cls=${C##*:}
    echo "=== train $name rank $R $(date +%H:%M:%S) ==="
    $PY train_para.py ../data/$name $cls ../ckpts/${name}_r${R}.pt --rank $R --steps 800 --lr 1e-4 --seed 0 2>&1 | grep -E "saved|step  799"
  done
done
echo "RANK_SWEEP_TRAIN_DONE"
