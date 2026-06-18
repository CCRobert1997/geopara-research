#!/usr/bin/env python3
"""Figure §O — captured-energy vs rank budget, GeoMerge vs γ-cap (min & mean per-concept)."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
G="/home/ubuntu/shangyu_comfyui/geopara_research"
d=json.load(open(f"{G}/results/captured_vs_budget.json"))
fig,axes=plt.subplots(1,len(d),figsize=(5.2*len(d),4.0),sharey=True)
if len(d)==1: axes=[axes]
for ax,(k,c) in zip(axes,d.items()):
    rp=[r["rp"] for r in c]
    ax.plot(rp,[r["geo_min"] for r in c],"-o",color="#1f77b4",ms=4,label="GeoMerge (min)")
    ax.plot(rp,[r["geo_mean"] for r in c],"--",color="#1f77b4",alpha=.6,label="GeoMerge (mean)")
    ax.plot(rp,[r["gcap_min"] for r in c],"-s",color="#d62728",ms=4,label="γ-cap (min)")
    ax.plot(rp,[r["gcap_mean"] for r in c],"--",color="#d62728",alpha=.6,label="γ-cap (mean)")
    ax.set_title(f"{k} concepts"); ax.set_xlabel("rank budget r'"); ax.grid(alpha=.3)
    ax.fill_between(rp,[r["gcap_min"] for r in c],[r["geo_min"] for r in c],color="#1f77b4",alpha=.08)
axes[0].set_ylabel("per-concept captured energy"); axes[0].legend(fontsize=8,loc="upper left")
fig.suptitle("Captured energy vs rank budget — GeoMerge balances all concepts; γ-cap starves the min",fontsize=10)
fig.tight_layout(); fig.savefig(f"{G}/figures/fig_captured_vs_budget.png",dpi=130)
print("saved figures/fig_captured_vs_budget.png")
