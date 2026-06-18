#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
until grep -q PHASE4_DONE _phase4.log 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] phase4 done -> phase5 (GPU)"
$PY merge_seed_variance.py > _seedvar.log 2>&1 || true; echo "[$(date +%H:%M:%S)] merge_seed_variance done"
$PY style_content_merge.py > _stylecont.log 2>&1 || true; echo "[$(date +%H:%M:%S)] style_content done"
$PY weighted_k3.py         > _wk3.log 2>&1 || true; echo "[$(date +%H:%M:%S)] weighted_k3 done"
$PY sampler_sensitivity.py > _sampsens.log 2>&1 || true; echo "[$(date +%H:%M:%S)] sampler_sensitivity done"
echo PHASE5_DONE
