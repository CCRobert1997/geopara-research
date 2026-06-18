#!/usr/bin/env python3
"""PHASE6 §T — full pairwise subspace-overlap heatmap across all 8 independent-init concepts (rank 8).
Confirms near-orthogonality of separately-trained reductive subspaces (the §B finding, all pairs).
MEASURED (CPU). system=GeoPaRa."""
import os, json, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
G="/home/ubuntu/shangyu_comfyui/geopara_research"; CK=f"{G}/ckpts"
NAMES=["dog","sunglasses","backpack","teapot","candle","rc_car","watercolor","sketch"]
R=8
def overlap(Qa,Qb): return (torch.linalg.matrix_norm(Qa.t()@Qb)**2/Qa.shape[1]).item()
def main():
    D={n:torch.load(f"{CK}/{n}_indep_r{R}.pt",map_location="cpu")["Qs"] for n in NAMES if os.path.exists(f"{CK}/{n}_indep_r{R}.pt")}
    ns=[n for n in NAMES if n in D]; layers=[L for L in D[ns[0]] if all(L in D[n] for n in ns)]
    M=np.zeros((len(ns),len(ns)))
    for i,a in enumerate(ns):
        for j,b in enumerate(ns):
            M[i,j]=sum(overlap(D[a][L],D[b][L]) for L in layers)/len(layers)
    off=[M[i,j] for i in range(len(ns)) for j in range(len(ns)) if i!=j]
    print(f"  off-diagonal overlap: mean {np.mean(off):.4f}  max {np.max(off):.4f}  (rank/d≈{R/640:.4f} random baseline)")
    json.dump({"names":ns,"matrix":M.tolist(),"offdiag_mean":float(np.mean(off)),"offdiag_max":float(np.max(off))},
              open(f"{G}/results/overlap_heatmap.json","w"),indent=2)
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(M,vmin=0,vmax=1,cmap="viridis")
    ax.set_xticks(range(len(ns))); ax.set_yticks(range(len(ns))); ax.set_xticklabels(ns,rotation=45,ha="right",fontsize=8); ax.set_yticklabels(ns,fontsize=8)
    for i in range(len(ns)):
        for j in range(len(ns)): ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",color="w" if M[i,j]<.6 else "k",fontsize=7)
    ax.set_title(f"Pairwise subspace overlap (independent init)\noff-diag mean {np.mean(off):.3f} → near-orthogonal")
    fig.colorbar(im,fraction=0.046); fig.tight_layout(); fig.savefig(f"{G}/figures/fig_overlap_heatmap.png",dpi=130)
    print("OVERLAP_HEATMAP_DONE")
if __name__=="__main__": main()
