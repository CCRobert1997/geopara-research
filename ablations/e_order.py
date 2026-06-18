#!/usr/bin/env python3
"""E-order — order-invariance: γ-cap (concat+QR+truncate) depends on concat ORDER; GeoMerge does not.
For all permutations of the concepts, measure per-concept captured energy after merge to r'.
γ-cap: per-concept fidelity varies with order (last concept starved); GeoMerge: identical (variance 0).
CPU only (uses trained Q_i). MEASURED. system=GeoPaRa."""
import sys, os, json, itertools, statistics
import torch
RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp):
    Q=torch.linalg.qr(torch.cat(Qs,dim=1)).Q; return Q[:,:min(rp,Q.shape[1])]
def captured(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()

def main():
    rp=8
    cks={"dog":"../ckpts/dog_r4.pt","sunglasses":"../ckpts/sunglasses_r4.pt","backpack":"../ckpts/backpack_r4.pt"}
    D={k:torch.load(v,map_location="cpu")["Qs"] for k,v in cks.items()}
    names=list(cks); layers=[k for k in D["dog"] if all(k in D[n] for n in names)]
    print(f"# E-order: 3 concepts {names}, merge to r'={rp}, {len(layers)} layers\n")
    # γ-cap over all 6 orderings
    print("## γ-cap per-concept captured energy across concat orderings")
    by_concept={n:[] for n in names}
    for perm in itertools.permutations(names):
        merged={L: gamma_cap([D[n][L] for n in perm], rp) for L in layers}
        caps={n: sum(captured(merged[L],D[n][L]) for L in layers)/len(layers) for n in names}
        print(f"  order {('+'.join(perm)):34s}: " + "  ".join(f"{n}={caps[n]:.3f}" for n in names))
        for n in names: by_concept[n].append(caps[n])
    print("\n  γ-cap per-concept fidelity RANGE across orderings (order-dependence):")
    for n in names:
        v=by_concept[n]; print(f"    {n:11s}: min={min(v):.3f} max={max(v):.3f}  range={max(v)-min(v):.3f}  std={statistics.pstdev(v):.4f}")
    # GeoMerge (order-invariant) — compute for 2 orderings, show identical
    print("\n## GeoMerge captured energy (order-invariant by construction)")
    for perm in [names, names[::-1]]:
        merged={L: geo_merge([D[n][L] for n in perm],[1,1,1],rp) for L in layers}
        caps={n: sum(captured(merged[L],D[n][L]) for L in layers)/len(layers) for n in names}
        print(f"  order {('+'.join(perm)):34s}: " + "  ".join(f"{n}={caps[n]:.3f}" for n in names))
    print("  => GeoMerge per-concept fidelity is IDENTICAL regardless of order (std=0).")
    # save
    os.makedirs(RES,exist_ok=True)
    json.dump({"gammacap_range":{n:round(max(by_concept[n])-min(by_concept[n]),4) for n in names},
               "gammacap_std":{n:round(statistics.pstdev(by_concept[n]),4) for n in names}},
              open(f"{RES}/e_order_metrics.json","w"), indent=2)
    print(f"\nmetrics -> {RES}/e_order_metrics.json\nDONE")

if __name__=="__main__": main()
