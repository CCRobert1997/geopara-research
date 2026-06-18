#!/usr/bin/env python3
"""PHASE4 §O — captured-energy vs rank budget (fine sweep). At fixed k, sweep r' from R to k*R and
record min/mean per-concept captured for GeoMerge vs γ-cap. Gives the trade-off curve (figure data).
MEASURED (CPU, independent-init). system=GeoPaRa."""
import os, json, torch
G="/home/ubuntu/shangyu_comfyui/geopara_research"; CK=f"{G}/ckpts"
NAMES=["dog","sunglasses","backpack","teapot","candle","rc_car","watercolor","sketch"]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def cap(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def main():
    R=8
    D={n:torch.load(f"{CK}/{n}_indep_r{R}.pt",map_location="cpu")["Qs"] for n in NAMES if os.path.exists(f"{CK}/{n}_indep_r{R}.pt")}
    ns=[n for n in NAMES if n in D]; layers=[L for L in D[ns[0]] if all(L in D[n] for n in ns)]
    out={}
    for k in [4,6]:
        if k>len(ns): continue
        sub=ns[:k]; curve=[]
        for rp in range(R, k*R, max(1,(k*R-R)//12)):
            gm={L:geo_merge([D[n][L] for n in sub],[1]*k,rp) for L in layers}
            gc={L:gamma_cap([D[n][L] for n in sub],rp) for L in layers}
            def stats(M_):
                per=[sum(cap(M_[L],D[n][L]) for L in layers)/len(layers) for n in sub]
                return round(min(per),3),round(sum(per)/len(per),3)
            gmn,gme=stats(gm); gcn,gce=stats(gc)
            curve.append({"rp":rp,"geo_min":gmn,"geo_mean":gme,"gcap_min":gcn,"gcap_mean":gce})
        out[f"k{k}"]=curve
        print(f"  k{k}: rp {curve[0]['rp']}..{curve[-1]['rp']}  geo_min {curve[0]['geo_min']}->{curve[-1]['geo_min']}  gcap_min {curve[0]['gcap_min']}->{curve[-1]['gcap_min']}",flush=True)
    json.dump(out,open(f"{G}/results/captured_vs_budget.json","w"),indent=2); print("CAPTURED_VS_BUDGET_DONE")
if __name__=="__main__": main()
