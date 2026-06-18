#!/usr/bin/env python3
"""E-rank — does GeoMerge's advantage grow with rank / compression? (CPU captured-energy analysis)
For rank R in {4,8,16}: load 3 trained Q_i (R), merge to r' in {R, 2R, 3R} (compression Σrᵢ=3R -> r').
Report min per-concept captured energy GeoMerge vs γ-cap. Hypothesis: at higher R + stronger
compression (r' near R), γ-cap starves later concepts much more; GeoMerge stays balanced.
CPU only. MEASURED. system=GeoPaRa."""
import os, json, itertools, statistics, torch
RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"; CK="/home/ubuntu/shangyu_comfyui/geopara_research/ckpts"
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp):
    Q=torch.linalg.qr(torch.cat(Qs,dim=1)).Q; return Q[:,:min(rp,Q.shape[1])]
def captured(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def order_std(D,names,layers,rp):  # γ-cap min-captured std across orderings
    mins=[]
    for perm in itertools.permutations(names):
        merged={L:gamma_cap([D[n][L] for n in perm],rp) for L in layers}
        mins.append(min(sum(captured(merged[L],D[n][L]) for L in layers)/len(layers) for n in names))
    return statistics.pstdev(mins)

def main():
    names=["dog","sunglasses","backpack"]; rows=[]
    print("# E-rank sweep: GeoMerge vs γ-cap min per-concept captured energy, vs rank & compression\n")
    print(f"{'rank':>4} {'r prime':>8} {'compress':>9} {'Geo min':>9} {'γcap min':>9} {'Δ(Geo-γ)':>9} {'γ order-std':>11}")
    for R in [4,8,16]:
        paths={n:f"{CK}/{n}_r{R}.pt" for n in names}
        if not all(os.path.exists(p) for p in paths.values()):
            print(f"  rank {R}: ckpts not ready — skip"); continue
        D={n:torch.load(p,map_location="cpu")["Qs"] for n,p in paths.items()}
        layers=[k for k in D["dog"] if all(k in D[n] for n in names)]
        for rp in sorted(set([R, R+R//2, 2*R, 3*R])):
            if rp>3*R: continue
            gm={L:geo_merge([D[n][L] for n in names],[1,1,1],rp) for L in layers}
            gc={L:gamma_cap([D[n][L] for n in names],rp) for L in layers}
            gmin=min(sum(captured(gm[L],D[n][L]) for L in layers)/len(layers) for n in names)
            cmin=min(sum(captured(gc[L],D[n][L]) for L in layers)/len(layers) for n in names)
            ostd=order_std(D,names,layers,rp)
            comp=f"{3*R}->{rp}"
            print(f"{R:>4} {rp:>8} {comp:>9} {gmin:>9.3f} {cmin:>9.3f} {gmin-cmin:>+9.3f} {ostd:>11.4f}")
            rows.append({"rank":R,"rprime":rp,"geo_min":round(gmin,3),"gcap_min":round(cmin,3),
                         "delta":round(gmin-cmin,3),"gcap_order_std":round(ostd,4)})
    os.makedirs(RES,exist_ok=True); json.dump(rows,open(f"{RES}/e_rank_sweep.json","w"),indent=2)
    print(f"\nmetrics -> {RES}/e_rank_sweep.json\nDONE")

if __name__=="__main__": main()
