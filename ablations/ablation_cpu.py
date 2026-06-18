#!/usr/bin/env python3
"""APPENDIX CPU analyses (fast, no GPU): (1) init-artifact — same-init vs independent-init overlap;
(2) captured-energy merge sweep (indep set) k × budget × method. MEASURED. system=GeoPaRa."""
import os, json, itertools, torch
G="/home/ubuntu/shangyu_comfyui/geopara_research"; CK=f"{G}/ckpts"; RES=f"{G}/results"
NAMES=["dog","sunglasses","backpack","watercolor","sketch","teapot","candle","rc_car"]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def captured(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def load(tag,R):
    d={}
    for n in NAMES:
        p=f"{CK}/{n}{('_'+tag) if tag else ''}_r{R}.pt"
        if os.path.exists(p): d[n]=torch.load(p,map_location="cpu")["Qs"]
    return d
def overlap_pair(Qa,Qb,layers,R):
    return sum((torch.linalg.matrix_norm(Qa[L].t()@Qb[L])**2/R).item() for L in layers)/len(layers)
def main():
    R=8
    # (1) init artifact
    print("# (1) init-artifact: mean pairwise overlap (same-init seed vs independent seeds), rank 8")
    res_overlap={}
    for tag,label in [("","same-init (shared seed 0)"),("indep","independent (distinct seeds)")]:
        D=load(tag,R)
        if len(D)<2: print(f"  [{label}] <2 ckpts — skip"); continue
        ns=list(D); layers=[L for L in D[ns[0]] if all(L in D[n] for n in ns)]
        ovs=[overlap_pair(D[a],D[b],layers,R) for a,b in itertools.combinations(ns,2)]
        res_overlap[tag or "sameinit"]={"n_concepts":len(ns),"mean_overlap":round(sum(ovs)/len(ovs),4),
                                        "min":round(min(ovs),4),"max":round(max(ovs),4)}
        print(f"  {label:34s}: mean overlap={sum(ovs)/len(ovs):.4f}  (n={len(ns)} concepts, {len(ovs)} pairs)")
    json.dump(res_overlap,open(f"{RES}/ablation_init_overlap.json","w"),indent=2)
    # (2) captured-energy merge sweep on indep set
    print("\n# (2) captured-energy merge sweep (independent-init), GeoMerge vs γ-cap min-per-concept")
    D=load("indep",R)
    if len(D)>=2:
        ns=list(D); layers=[L for L in D[ns[0]] if all(L in D[n] for n in ns)]
        rows=[]
        print(f"{'k':>3}{'Σ':>5}{'r_prime':>8}{'compress':>10}{'Geo min':>9}{'γcap min':>9}{'Δ':>7}")
        for k in [2,3,4,6,8]:
            if k>len(ns): continue
            sub=ns[:k]; Sig=k*R
            for rp in sorted(set([R, k*R//2, 2*R, Sig])):
                if rp>Sig: continue
                gm={L:geo_merge([D[n][L] for n in sub],[1]*k,rp) for L in layers}
                gc={L:gamma_cap([D[n][L] for n in sub],rp) for L in layers}
                gmin=min(sum(captured(gm[L],D[n][L]) for L in layers)/len(layers) for n in sub)
                cmin=min(sum(captured(gc[L],D[n][L]) for L in layers)/len(layers) for n in sub)
                print(f"{k:>3}{Sig:>5}{rp:>8}{f'{Sig}->{rp}':>10}{gmin:>9.3f}{cmin:>9.3f}{gmin-cmin:>+7.3f}")
                rows.append({"k":k,"Sigma":Sig,"rprime":rp,"geo_min":round(gmin,3),"gcap_min":round(cmin,3),"delta":round(gmin-cmin,3)})
        json.dump(rows,open(f"{RES}/ablation_captured_indep.json","w"),indent=2)
    print("\nABLATION_CPU_DONE")
if __name__=="__main__": main()
