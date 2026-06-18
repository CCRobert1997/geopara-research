#!/usr/bin/env python3
"""R2 — many-concept merge (5 concepts), worst-concept fidelity + γ-cap order-sensitivity.
GO (per pre-reg): worst concept (γ-cap min) rescued by GeoMerge by >= +0.05 AND γ-cap order std > 0
while GeoMerge ~0. CPU (trained Qi). MEASURED. system=GeoPaRa."""
import os, json, random, statistics, torch
random.seed(0)
CK="/home/ubuntu/shangyu_comfyui/geopara_research/ckpts"; RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def captured(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def main():
    R=4; concepts=["dog","sunglasses","backpack","watercolor","sketch"]
    avail=[c for c in concepts if os.path.exists(f"{CK}/{c}_r{R}.pt")]
    Q={c:torch.load(f"{CK}/{c}_r{R}.pt",map_location="cpu")["Qs"] for c in avail}
    layers=[k for k in Q[avail[0]] if all(k in Q[c] for c in avail)]
    k=len(avail); Sig=k*R
    print(f"# R2: {k} concepts {avail}, rank {R}, Σ={Sig}, layers={len(layers)}\n")
    print(f"{'r prime':>8} {'compress':>10} {'Geo min':>8} {'γcap min':>9} {'Δworst':>8} {'γcap order-std':>14}")
    rows=[]
    for rp in [R, 2*R, 3*R, Sig]:
        gm={L:geo_merge([Q[c][L] for c in avail],[1]*k,rp) for L in layers}
        gmin=min(sum(captured(gm[L],Q[c][L]) for L in layers)/len(layers) for c in avail)
        gc={L:gamma_cap([Q[c][L] for c in avail],rp) for L in layers}
        cmin=min(sum(captured(gc[L],Q[c][L]) for L in layers)/len(layers) for c in avail)
        # γ-cap order sensitivity: 20 random orderings -> std of min-per-concept
        mins=[]
        for _ in range(20):
            perm=random.sample(avail,k); m={L:gamma_cap([Q[c][L] for c in perm],rp) for L in layers}
            mins.append(min(sum(captured(m[L],Q[c][L]) for L in layers)/len(layers) for c in avail))
        ostd=statistics.pstdev(mins)
        print(f"{rp:>8} {f'{Sig}->{rp}':>10} {gmin:>8.3f} {cmin:>9.3f} {gmin-cmin:>+8.3f} {ostd:>14.4f}")
        rows.append({"rprime":rp,"geo_min":round(gmin,3),"gcap_min":round(cmin,3),"delta_worst":round(gmin-cmin,3),"gcap_order_std":round(ostd,4)})
    os.makedirs(RES,exist_ok=True); json.dump(rows,open(f"{RES}/r2_manyconcept.json","w"),indent=2)
    print(f"\nmetrics -> {RES}/r2_manyconcept.json\nDONE")
if __name__=="__main__": main()
