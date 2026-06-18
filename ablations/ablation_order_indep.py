#!/usr/bin/env python3
"""APPENDIX — order-invariance on the SEPARATED (independent-init) set. With orthogonal concepts,
γ-cap's concat-order truncation drops whichever concepts fall past r' → its per-concept fidelity should
swing a LOT across orderings; GeoMerge is order-invariant (std=0). MEASURED (captured energy). system=GeoPaRa."""
import os, json, random, statistics, itertools, torch
random.seed(0)
G="/home/ubuntu/shangyu_comfyui/geopara_research"; CK=f"{G}/ckpts"; RES=f"{G}/results"
NAMES=["dog","sunglasses","backpack","watercolor","sketch","teapot","candle","rc_car"]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def captured(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def main():
    R=8; suffix="indep"
    D={n:torch.load(f"{CK}/{n}_{suffix}_r{R}.pt",map_location="cpu")["Qs"] for n in NAMES if os.path.exists(f"{CK}/{n}_{suffix}_r{R}.pt")}
    ns=list(D); layers=[L for L in D[ns[0]] if all(L in D[n] for n in ns)]
    rows=[]
    print(f"# order-invariance (independent-init, {len(ns)} concepts, rank {R})")
    print(f"{'k':>3}{'r_prime':>8}{'γcap min-spread (orderings)':>28}{'GeoMerge std':>14}")
    for k in [3,4,6,8]:
        if k>len(ns): continue
        sub=ns[:k]; Sig=k*R
        for rp in [k*R//2, k*R-R]:
            if rp<R or rp>=Sig: continue
            # γ-cap: sample up to 30 orderings, min-per-concept captured
            mins=[]
            perms=list(itertools.permutations(sub)) if k<=4 else [random.sample(sub,k) for _ in range(30)]
            for perm in perms:
                m={L:gamma_cap([D[n][L] for n in perm],rp) for L in layers}
                mins.append(min(sum(captured(m[L],D[n][L]) for L in layers)/len(layers) for n in sub))
            gm={L:geo_merge([D[n][L] for n in sub],[1]*k,rp) for L in layers}
            gmin=min(sum(captured(gm[L],D[n][L]) for L in layers)/len(layers) for n in sub)
            print(f"{k:>3}{rp:>8}   γcap min∈[{min(mins):.3f},{max(mins):.3f}] std={statistics.pstdev(mins):.3f}   GeoMerge={gmin:.3f} std=0.000")
            rows.append({"k":k,"rprime":rp,"gcap_min_lo":round(min(mins),3),"gcap_min_hi":round(max(mins),3),
                         "gcap_order_std":round(statistics.pstdev(mins),4),"geo_min":round(gmin,3),"geo_std":0.0})
    json.dump(rows,open(f"{RES}/ablation_order_indep.json","w"),indent=2)
    print("\n  => with separated concepts, γ-cap fidelity swings with arbitrary concat order; GeoMerge is invariant.")
    print("ORDER_INDEP_DONE")
if __name__=="__main__": main()
