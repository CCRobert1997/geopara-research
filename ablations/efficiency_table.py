#!/usr/bin/env python3
"""PHASE4 §N — efficiency: adapter param-count per rank, and merge-time GeoMerge vs γ-cap (timed).
Both merges are negligible vs training; GeoMerge adds one SVD. MEASURED (CPU). system=GeoPaRa."""
import os, json, time, torch
G="/home/ubuntu/shangyu_comfyui/geopara_research"; CK=f"{G}/ckpts"
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def main():
    out={"params_per_rank":{},"merge_time_ms":{}}
    # param count per rank from a real ckpt (sum over injected layers of d*r)
    for r in [4,8,16]:
        ck=f"{CK}/dog_r{r}.pt"
        if not os.path.exists(ck): continue
        Qs=torch.load(ck,map_location="cpu")["Qs"]
        n=sum(Q.numel() for Q in Qs.values()); out["params_per_rank"][f"r{r}"]={"adapter_params":n,"n_layers":len(Qs)}
        print(f"  r{r}: {n:,} adapter params over {len(Qs)} layers",flush=True)
    # merge timing: k concepts, rank 8, budget = k*4, averaged over layers and 20 reps
    NAMES=["dog","sunglasses","backpack","teapot","candle","rc_car"]
    D={n:torch.load(f"{CK}/{n}_indep_r8.pt",map_location="cpu")["Qs"] for n in NAMES if os.path.exists(f"{CK}/{n}_indep_r8.pt")}
    layers=list(next(iter(D.values())))
    for k in [2,4,6]:
        sub=[n for n in NAMES if n in D][:k]
        if len(sub)<k: continue
        rp=k*4
        for meth,fn in [("geo",lambda Qs:geo_merge(Qs,[1]*k,rp)),("gcap",lambda Qs:gamma_cap(Qs,rp))]:
            t=time.time()
            for _ in range(20):
                for L in layers: fn([D[n][L] for n in sub])
            ms=round((time.time()-t)/20/len(layers)*1000,4)
            out["merge_time_ms"].setdefault(f"k{k}",{})[meth]=ms
        print(f"  k{k}: geo={out['merge_time_ms'][f'k{k}']['geo']}ms gcap={out['merge_time_ms'][f'k{k}']['gcap']}ms (per layer)",flush=True)
    json.dump(out,open(f"{G}/results/efficiency_table.json","w"),indent=2); print("EFFICIENCY_DONE")
if __name__=="__main__": main()
