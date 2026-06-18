#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
until grep -q DINO_VS_K_DONE _dinovsk.log 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] dino_vs_k done -> phase8 (GPU)"
$PY ref_count_ablation.py  > _refcount.log 2>&1 || true; echo "[$(date +%H:%M:%S)] ref_count done"
$PY fidelity_all_ranks.py  > _fidall.log 2>&1 || true; echo "[$(date +%H:%M:%S)] fidelity_all done"
echo PHASE8_DONE
