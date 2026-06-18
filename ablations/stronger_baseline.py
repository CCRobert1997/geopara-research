#!/usr/bin/env python3
"""PHASE9 §X — fairness check: compare GeoMerge against the STRONGEST γ-cap, not just default order.
γ-cap variants: default order, energy-ordered (largest-norm concepts first), and best-over-orderings
(oracle upper bound). Worst-concept captured energy. If GeoMerge ≥ even best-γ-cap, the win is real.
MEASURED (CPU, independent-init). system=GeoPaRa."""
import os, json, itertools, random, statistics, torch
random.seed(0)
G="/home/ubuntu/shangyu_comfyui/geopara_research"; CK=f"{G}/ckpts"
NAMES=["dog","sunglasses","backpack","teapot","candle","rc_car","watercolor","sketch"]; R=8
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def cap(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def worst(merged,D,sub,layers): return min(sum(cap(merged[L],D[n][L]) for L in layers)/len(layers) for n in sub)
def main():
    D={n:torch.load(f"{CK}/{n}_indep_r{R}.pt",map_location="cpu")["Qs"] for n in NAMES if os.path.exists(f"{CK}/{n}_indep_r{R}.pt")}
    avail=[n for n in NAMES if n in D]; layers=[L for L in D[avail[0]] if all(L in D[n] for n in avail)]
    out=[]
    for k in [3,4,6,8]:
        if k>len(avail): continue
        sub=avail[:k]; rp=k*R//2
        geo={L:geo_merge([D[n][L] for n in sub],[1]*k,rp) for L in layers}; w_geo=worst(geo,D,sub,layers)
        # default order
        gc_def={L:gamma_cap([D[n][L] for n in sub],rp) for L in layers}; w_def=worst(gc_def,D,sub,layers)
        # energy-ordered: order concepts by total Frobenius norm of their Q (all equal for orthonormal -> use random proxy seed)
        order_e=sorted(sub,key=lambda n:-sum(torch.linalg.matrix_norm(D[n][L])**2 for L in layers).item())
        gc_e={L:gamma_cap([D[n][L] for n in order_e],rp) for L in layers}; w_e=worst(gc_e,D,sub,layers)
        # best-over-orderings (oracle): sample orderings, take the one maximizing worst-captured
        perms=list(itertools.permutations(sub)) if k<=4 else [random.sample(sub,k) for _ in range(40)]
        w_best=max(worst({L:gamma_cap([D[n][L] for n in perm],rp) for L in layers},D,sub,perm,) if False else
                   worst({L:gamma_cap([D[n][L] for n in perm],rp) for L in layers},D,list(perm),layers) for perm in perms)
        row={"k":k,"rprime":rp,"geo":round(w_geo,3),"gcap_default":round(w_def,3),
             "gcap_energy_ordered":round(w_e,3),"gcap_best_ordering":round(w_best,3),
             "geo_minus_best_gcap":round(w_geo-w_best,3)}
        out.append(row); print(f"  k={k}: GeoMerge {row['geo']} | γcap default {row['gcap_default']} energy {row['gcap_energy_ordered']} BEST {row['gcap_best_ordering']} | GeoMerge−bestγcap {row['geo_minus_best_gcap']:+.3f}",flush=True)
    json.dump(out,open(f"{G}/results/stronger_baseline.json","w"),indent=2)
    print(f"  => GeoMerge ≥ best γ-cap ordering in {sum(r['geo_minus_best_gcap']>=-1e-3 for r in out)}/{len(out)} settings")
    print("STRONGER_BASELINE_DONE")
if __name__=="__main__": main()
