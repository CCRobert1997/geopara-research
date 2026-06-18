#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
until grep -q PHASE10_DONE _phase10.log 2>/dev/null; do sleep 30; done
echo "[$(date +%H:%M:%S)] phase10 done -> phase11 (galleries)"
$PY galleries_xl.py > _xlgal.log 2>&1 || true; echo "[$(date +%H:%M:%S)] galleries_xl done"
echo PHASE11_DONE
