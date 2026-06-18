#!/usr/bin/env python3
"""Generate appendix figures from completed JSONs (CPU, matplotlib). MEASURED data only."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
G="/home/ubuntu/shangyu_comfyui/geopara_research"; R=f"{G}/results"; F=f"{G}/figures"
def J(n): return json.load(open(f"{R}/{n}"))

# Fig 1 — rank-fidelity curves (§K)
d=J("rank_fidelity.json")
fig,(a1,a2)=plt.subplots(1,2,figsize=(9,3.6))
for n,rr in d.items():
    rs=[int(k[1:]) for k in rr]; a1.plot(rs,[v['clip_i'] for v in rr.values()],"-o",label=n)
    a2.plot(rs,[v['dino_i'] for v in rr.values()],"-o",label=n)
a1.set_title("CLIP-I vs rank"); a2.set_title("DINO-I (identity) vs rank")
for a in (a1,a2): a.set_xlabel("reductive rank r"); a.set_xticks([4,8,16]); a.grid(alpha=.3)
a1.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{F}/fig_rank_fidelity.png",dpi=130); plt.close(fig)

# Fig 2 — rank-16 merge worst-case ΔDINO-I (§D′)
d=J("benchmark_indep_r16.json")["merge"]
labs=[f"k{m['k']}\nr'{m['rprime']}" for m in d]; dd=[m['delta_dino_i_min'] for m in d]; dc=[m['delta_clip_i_min'] for m in d]
x=np.arange(len(d)); fig,ax=plt.subplots(figsize=(9,3.4))
ax.bar(x-0.2,dd,0.4,label="ΔDINO-I_min",color="#1f77b4"); ax.bar(x+0.2,dc,0.4,label="ΔCLIP-I_min",color="#ff7f0e")
ax.axhline(0,color="k",lw=.8); ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=7)
ax.set_title("Rank-16 merge: GeoMerge − γ-cap (worst-case image metric)  [mean ΔDINO-I_min=+0.099]")
ax.legend(); ax.grid(alpha=.3,axis="y"); fig.tight_layout(); fig.savefig(f"{F}/fig_rank16_merge.png",dpi=130); plt.close(fig)

# Fig 3 — §H objective: GeoMerge vs concat-QR vs random (compressive configs)
d=[x for x in J("ablation_numeric_scale.json") if x['rprime']<x['k']*x['r']]
d=sorted(d,key=lambda z:(z['d'],z['k'],z['rprime']))
x=np.arange(len(d)); fig,ax=plt.subplots(figsize=(11,3.4))
ax.plot(x,[z['f_geo'] for z in d],"-o",ms=3,label="GeoMerge (optimal)",color="#1f77b4")
ax.plot(x,[z['f_concatqr'] for z in d],"-s",ms=3,label="concat+QR (γ-cap)",color="#d62728")
ax.plot(x,[z['f_random'] for z in d],":",label="random",color="gray",alpha=.6)
ax.set_title("§H merge objective f(P) across 66 compressive configs — GeoMerge is the lower envelope (100% win)")
ax.set_xlabel("config index (sorted by d,k,r')"); ax.set_ylabel("f(P) lower=better"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{F}/fig_numscale_objective.png",dpi=130); plt.close(fig)

# Fig 4 — §C captured-energy: GeoMerge vs γ-cap min (separated concepts)
try:
    d=J("ablation_captured_indep.json")
    rows=d if isinstance(d,list) else d.get("rows",[])
    if rows:
        labs=[f"k{r.get('k','?')}/{r.get('rprime',r.get('rp','?'))}" for r in rows]
        g=[r.get('geo_min',r.get('geomerge_min')) for r in rows]; c=[r.get('gcap_min',r.get('gammacap_min')) for r in rows]
        x=np.arange(len(rows)); fig,ax=plt.subplots(figsize=(8,3.4))
        ax.bar(x-0.2,g,0.4,label="GeoMerge min",color="#1f77b4"); ax.bar(x+0.2,c,0.4,label="γ-cap min",color="#d62728")
        ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=7,rotation=30); ax.set_title("§C captured energy (worst concept) — separated concepts")
        ax.legend(); ax.grid(alpha=.3,axis="y"); fig.tight_layout(); fig.savefig(f"{F}/fig_captured_C.png",dpi=130); plt.close(fig)
        print("fig_captured_C ok")
except Exception as e: print("captured_C skipped:",e)

# Fig 5 — §J training ablations
d=J("ablation_train_variants.json")
fig,(a1,a2)=plt.subplots(1,2,figsize=(9,3.4))
ks=list(d['layers']); a1.bar([k+"\nlayers" for k in ks],[d['layers'][k]['clip_i'] for k in ks],color="#1f77b4",alpha=.8,label="CLIP-I")
a1.bar([k+"\nlayers" for k in ks],[d['layers'][k]['dino_i'] for k in ks],color="#ff7f0e",alpha=.5,label="DINO-I")
a1.set_ylim(0.7,0.95); a1.set_title("§J layer-subset"); a1.legend(fontsize=8)
sv=d['seed_variance']['vals']; a2.plot(range(len(sv)),sv,"-o",color="#2ca02c"); a2.axhline(d['seed_variance']['clip_i_mean'],ls="--",color="gray")
a2.set_title(f"§J seed-variance CLIP-I = {d['seed_variance']['clip_i_mean']}±{d['seed_variance']['clip_i_std']}")
a2.set_xlabel("seed"); a2.set_ylim(0.88,0.93); a2.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{F}/fig_train_ablations.png",dpi=130); plt.close(fig)
print("FIGURES_DONE")
