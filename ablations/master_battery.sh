#!/bin/bash
cd /home/ubuntu/shangyu_comfyui/geopara_research/ablations
PY=/home/ubuntu/shangyu_comfyui/venvs/comfyui/bin/python
log(){ echo "[$(date +%H:%M:%S)] $*"; }
# 1. wait for more-concepts (data + their ckpts) then train the independent-init set
until grep -q MORE_CONCEPTS_DONE _more.log 2>/dev/null; do sleep 30; done
log "more-concepts done -> train indep set"
RANKS=8,4 $PY train_indep.py >> _indep.log 2>&1 || true
log "indep training done"
# 2. CPU ablations (init-artifact + captured-energy sweep)
$PY ablation_cpu.py > _ablcpu.log 2>&1 || true; log "ablation_cpu done"
# 3. composition (improvement attempt, un-floored presence metric)
$PY composition.py indep 8 > _comp.log 2>&1 || true; log "composition done"
# 4. main benchmark (single-concept fidelity + merge, CLIP-I + DINO-I)
$PY benchmark.py --ranks 8 --budgets 16,24,32 --k 4,6,8 --suffix indep > _bench.log 2>&1 || true; log "benchmark done"
log "BATTERY_PHASE1_DONE"
