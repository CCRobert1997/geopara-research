#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
until grep -q PHASE5_DONE _phase5.log 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] phase5 done -> phase6 (GPU)"
$PY merge_gallery_k4.py > _k4gal.log 2>&1 || true; echo "[$(date +%H:%M:%S)] merge_gallery_k4 done"
echo PHASE6_DONE
