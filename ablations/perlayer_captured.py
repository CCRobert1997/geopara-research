#!/usr/bin/env python3
"""PHASE6 §U — per-layer-group captured-energy breakdown. After a k=4 GeoMerge at budget r'=16, which
UNet attention depth (down/mid/up × q/k/v/out) retains the most concept subspace? Shows where reductive
identity lives. MEASURED (CPU). system=GeoPaRa."""
import os, json, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
G="/home/ubuntu/shangyu_comfyui/geopara_research"; CK=f"{G}/ckpts"
NAMES=["dog","sunglasses","backpack","teapot"]; R=8; rp=16
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def cap(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def group(name):
    blk = "down" if "down_blocks" in name else "mid" if "mid_block" in name else "up" if "up_blocks" in name else "other"
    proj = name.split(".")[-1]; proj = "out" if proj.startswith("to_out") else proj.replace("to_","")
    return blk, proj
def main():
    D={n:torch.load(f"{CK}/{n}_indep_r{R}.pt",map_location="cpu")["Qs"] for n in NAMES}
    layers=[L for L in D["dog"] if all(L in D[n] for n in NAMES)]
    merged={L:geo_merge([D[n][L] for n in NAMES],[1]*len(NAMES),rp) for L in layers}
    agg={}
    for L in layers:
        blk,proj=group(L); c=sum(cap(merged[L],D[n][L]) for n in NAMES)/len(NAMES)
        agg.setdefault((blk,proj),[]).append(c)
    out={f"{b}/{p}":round(float(np.mean(v)),3) for (b,p),v in sorted(agg.items())}
    byblk={}
    for (b,p),v in agg.items(): byblk.setdefault(b,[]).extend(v)
    out_blk={b:round(float(np.mean(v)),3) for b,v in byblk.items()}
    print("  by block:",out_blk); print("  by block/proj:",out)
    json.dump({"by_block":out_blk,"by_block_proj":out},open(f"{G}/results/perlayer_captured.json","w"),indent=2)
    ks=list(out); fig,ax=plt.subplots(figsize=(9,3.4)); ax.bar(ks,[out[k] for k in ks],color="#1f77b4")
    ax.set_xticklabels(ks,rotation=45,ha="right",fontsize=8); ax.set_ylabel("mean captured energy (k=4 GeoMerge, r'=16)")
    ax.set_title("§U per-layer concept retention after merge"); ax.grid(alpha=.3,axis="y")
    fig.tight_layout(); fig.savefig(f"{G}/figures/fig_perlayer_captured.png",dpi=130)
    print("PERLAYER_DONE")
if __name__=="__main__": main()
