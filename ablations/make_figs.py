#!/usr/bin/env python3
"""GeoPaRa figures from measured JSON/CSV. Run: uv run --with matplotlib python make_figs.py"""
import json, glob, csv, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R="/home/ubuntu/shangyu_comfyui/geopara_research/results"; F="/home/ubuntu/shangyu_comfyui/geopara_research/figures"
os.makedirs(F,exist_ok=True)

# --- C2 rank sweep: Δ(Geo-γ) min captured vs compression, by rank ---
try:
    rows=json.load(open(f"{R}/e_rank_sweep.json"))
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for rank in [4,8,16]:
        rr=[x for x in rows if x["rank"]==rank and x["rprime"]<3*rank]  # exclude full-union (Δ=0)
        if not rr: continue
        ax[0].plot([x["rprime"]/(3*rank) for x in rr],[x["geo_min"] for x in rr],"o-",label=f"GeoMerge r={rank}")
        ax[0].plot([x["rprime"]/(3*rank) for x in rr],[x["gcap_min"] for x in rr],"s--",label=f"γ-cap r={rank}")
        ax[1].plot([x["rprime"]/(3*rank) for x in rr],[x["delta"] for x in rr],"o-",label=f"rank {rank}")
    ax[0].set_xlabel("compression r'/Σrᵢ"); ax[0].set_ylabel("min per-concept captured energy"); ax[0].set_title("GeoMerge vs γ-cap (3 concepts)"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("compression r'/Σrᵢ"); ax[1].set_ylabel("Δ (GeoMerge − γ-cap)"); ax[1].set_title("GeoMerge advantage (small, shrinks with rank)"); ax[1].legend(fontsize=8); ax[1].axhline(0,color="k",lw=0.5)
    fig.tight_layout(); fig.savefig(f"{F}/fig_c2_ranksweep.png",dpi=130); plt.close(fig); print("fig_c2_ranksweep.png")
except Exception as e: print("ranksweep fig skip:",e)

# --- C2 order-invariance ---
try:
    od=json.load(open(f"{R}/e_order_metrics.json")); rng=od["gammacap_range"]
    fig,ax=plt.subplots(figsize=(5,4)); names=list(rng)
    ax.bar(range(len(names)),[rng[n] for n in names],color="#d9534f",label="γ-cap (order-dependent range)")
    ax.bar(range(len(names)),[0]*len(names),color="#5cb85c",label="GeoMerge (order-invariant = 0)")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names); ax.set_ylabel("per-concept fidelity range across orderings")
    ax.set_title("Order-invariance: GeoMerge=0 vs γ-cap"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(f"{F}/fig_c2_order.png",dpi=130); plt.close(fig); print("fig_c2_order.png")
except Exception as e: print("order fig skip:",e)

# --- P-1 cond(B) drift + loss ---
def load_csv(p):
    rows=list(csv.DictReader(open(p))); return [int(r["step"]) for r in rows],[float(r["loss_roll25"]) for r in rows],[float(r["cond_B"]) for r in rows]
try:
    import statistics as st
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for mode,col in [("vanilla","#d9534f"),("geo","#5cb85c")]:
        files=sorted(glob.glob(f"{R}/p1/p1_{mode}_s*.csv"))
        if not files: continue
        series=[load_csv(f) for f in files]; steps=series[0][0]
        loss_m=[st.mean([s[1][i] for s in series]) for i in range(len(steps))]
        cond_m=[st.mean([s[2][i] for s in series]) for i in range(len(steps))]
        cond_sd=[st.pstdev([s[2][i] for s in series]) for i in range(len(steps))]
        ax[0].plot(steps,cond_m,color=col,label=f"{mode}"); ax[0].fill_between(steps,[m-s for m,s in zip(cond_m,cond_sd)],[m+s for m,s in zip(cond_m,cond_sd)],color=col,alpha=0.15)
        ax[1].plot(steps,loss_m,color=col,label=f"{mode}")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("cond(B) = σmax/σmin (mean±std, 3 seeds)"); ax[0].set_title("C1: conditioning drift (vanilla B drifts; GeoPaRa Q≡orthonormal)"); ax[0].legend()
    ax[1].set_xlabel("step"); ax[1].set_ylabel("loss (rolling 25)"); ax[1].set_title("C1: training loss (quality parity, P3)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{F}/fig_p1_train.png",dpi=130); plt.close(fig); print("fig_p1_train.png")
except Exception as e: print("p1 fig skip:",e)
# --- P-1 lr-robustness: cond(B) vs lr (vanilla grows, geo flat) ---
try:
    rows=list(csv.DictReader(open(f"{R}/p1_lr_robust.csv")))
    lrs=sorted(set(float(r["lr"]) for r in rows))
    fig,ax=plt.subplots(figsize=(5.5,4))
    for mode,col in [("vanilla","#d9534f"),("geo","#5cb85c")]:
        c=[float(next(r for r in rows if float(r["lr"])==lr and r["mode"]==mode)["final_cond"]) for lr in lrs]
        ax.plot(lrs,c,"o-",color=col,label=mode)
    ax.set_xscale("log"); ax.set_xlabel("learning rate"); ax.set_ylabel("final cond(B)")
    ax.set_title("C1 lr-robustness: vanilla B ill-conditions; GeoPaRa ≡ 1"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{F}/fig_p1_lr.png",dpi=130); plt.close(fig); print("fig_p1_lr.png")
except Exception as e: print("p1 lr fig skip:",e)
print("DONE")
