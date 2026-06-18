#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
until grep -q PHASE2_DONE _phase2.log 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] phase2 done -> phase3"
$PY ablation_train_variants.py > _variants.log 2>&1 || true
echo PHASE3_DONE
