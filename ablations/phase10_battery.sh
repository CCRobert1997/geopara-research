#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
until grep -q BENCH_DONE _bench8restore.log 2>/dev/null; do sleep 30; done
echo "[$(date +%H:%M:%S)] rank8 restore done -> phase10"
$PY merge_seedvar_r16.py > _seedvarr16.log 2>&1 || true; echo "[$(date +%H:%M:%S)] seedvar_r16 done"
echo PHASE10_DONE
