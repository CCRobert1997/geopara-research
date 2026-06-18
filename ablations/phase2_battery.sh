#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
log(){ echo "[$(date +%H:%M:%S)] $*"; }
until grep -q BATTERY_PHASE1_DONE _battery.log 2>/dev/null; do sleep 60; done
log "phase1 done -> phase2"
$PY ablation_weighted.py > _weighted.log 2>&1 || true; log "weighted done"
$PY galleries.py > _gallery.log 2>&1 || true; log "galleries done"
RANKS=16 $PY train_indep.py >> _indep.log 2>&1 || true; log "indep rank16 done"
$PY benchmark.py --ranks 16 --budgets 24,32,48 --k 4,6,8 --suffix indep > _bench16.log 2>&1 || true; log "benchmark16 done"
$PY composition.py indep 16 > _comp16.log 2>&1 || true; log "composition16 done"
log "PHASE2_DONE"
