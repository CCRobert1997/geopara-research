#!/usr/bin/env python3
"""R1 decisive — GeoMerge advantage vs concept-pair OVERLAP (the curve valuable GO or NO-GO).
overlap(Qi,Qj) = mean over layers of ‖QiᵀQj‖²_F / r  (mean squared principal-angle cosine; 0=orthogonal,
1=identical). For each pair: merge to r'=r (Σ=2r -> r, strong compression), GeoMerge vs γ-cap min
captured energy -> advantage. Hypothesis: advantage grows monotonically as overlap drops.
CPU only (trained Qi). MEASURED. system=GeoPaRa."""
import os, json, itertools, torch
CK="/home/ubuntu/shangyu_comfyui/geopara_research/ckpts"; RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp):
    return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def captured(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def main():
    R=int(os.environ.get("RANK","4"))
    concepts=["dog","sunglasses","backpack","watercolor","sketch"]
    avail=[c for c in concepts if os.path.exists(f"{CK}/{c}_r{R}.pt")]
    Q={c:torch.load(f"{CK}/{c}_r{R}.pt",map_location="cpu")["Qs"] for c in avail}
    layers=[k for k in Q[avail[0]] if all(k in Q[c] for c in avail)]
    print(f"# R1 overlap->advantage (rank {R}), concepts {avail}, {len(layers)} layers, merge 2r->r' = {R}\n")
    print(f"{'pair':24s} {'overlap':>8s} {'Geo min':>8s} {'γcap min':>9s} {'advantage':>10s}")
    rows=[]
    for a,b in itertools.combinations(avail,2):
        ov=sum((torch.linalg.matrix_norm(Q[a][L].t()@Q[b][L])**2/R).item() for L in layers)/len(layers)
        rp=R   # compress 2r -> r (Σ=2R)
        gm={L:geo_merge([Q[a][L],Q[b][L]],[1,1],rp) for L in layers}
        gc={L:gamma_cap([Q[a][L],Q[b][L]],rp) for L in layers}
        gmin=min(sum(captured(gm[L],Q[x][L]) for L in layers)/len(layers) for x in (a,b))
        cmin=min(sum(captured(gc[L],Q[x][L]) for L in layers)/len(layers) for x in (a,b))
        kind=("obj-obj" if a in ["dog","sunglasses","backpack"] and b in ["dog","sunglasses","backpack"]
              else "style-style" if a in ["watercolor","sketch"] and b in ["watercolor","sketch"] else "content-style")
        print(f"{a+'+'+b:24s} {ov:>8.3f} {gmin:>8.3f} {cmin:>9.3f} {gmin-cmin:>+10.3f}  [{kind}]")
        rows.append({"pair":f"{a}+{b}","overlap":round(ov,4),"geo_min":round(gmin,4),"gcap_min":round(cmin,4),
                     "advantage":round(gmin-cmin,4),"kind":kind})
    rows.sort(key=lambda r:r["overlap"])
    # monotonicity check (Spearman-ish: advantage should rise as overlap falls)
    print("\n  sorted by overlap (low->high); advantage should DECREASE as overlap rises if hypothesis holds:")
    for r in rows: print(f"    overlap={r['overlap']:.3f}  advantage={r['advantage']:+.3f}  ({r['kind']})")
    os.makedirs(RES,exist_ok=True); json.dump(rows,open(f"{RES}/overlap_curve_r{R}.json","w"),indent=2)
    print(f"\nmetrics -> {RES}/overlap_curve_r{R}.json\nDONE")
if __name__=="__main__": main()
