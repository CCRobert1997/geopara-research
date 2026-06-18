#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
until grep -q PHASE3_DONE _phase3.log 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] phase3 done -> phase4 (GPU)"
$PY rank_fidelity.py   > _rankfid.log 2>&1 || true; echo "[$(date +%H:%M:%S)] rank_fidelity done"
$PY merge_gallery.py   > _mergegal.log 2>&1 || true; echo "[$(date +%H:%M:%S)] merge_gallery done"
$PY edit_under_merge.py> _editmerge.log 2>&1 || true; echo "[$(date +%H:%M:%S)] edit_under_merge done"
echo PHASE4_DONE
