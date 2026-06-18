#!/usr/bin/env python3
"""APPENDIX — geo_merge optimality at scale: win-rate & objective ratio vs concat+QR and random,
across dimension d, #concepts k, ranks, compression. Model-independent (synthetic orthonormal Qᵢ).
MEASURED numerically. Big table for the appendix. system=GeoPaRa."""
import json, random, itertools, torch
random.seed(0); torch.manual_seed(0)
RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"
def rand_orth(d,r): return torch.linalg.qr(torch.randn(d,r)).Q
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def concat_qr(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def proj(Q): return Q@Q.T
def fobj(P,Ps,ws): return sum(w*torch.linalg.matrix_norm(P-Pi)**2 for Pi,w in zip(Ps,ws)).item()

def main():
    rows=[]; print("# geo_merge optimality at scale (synthetic, MEASURED numerically)\n")
    print(f"{'d':>5}{'k':>4}{'r':>4}{'r_prime':>8}{'win%':>7}{'f_geo':>9}{'f_cat':>9}{'f_rand':>9}{'closedΔ':>9}")
    T=100
    for d in [64,256,1024]:
        for k in [2,3,5,8]:
            for r in [4,8]:
                for rp in [r, 2*r, k*r//2 or r]:
                    if rp>k*r: continue
                    wins=0; fg=fc=fr=0.0; cdiff=0.0
                    for _ in range(T):
                        Qs=[rand_orth(d,r) for _ in range(k)]; ws=[random.uniform(0.5,2) for _ in range(k)]
                        Ps=[proj(Q) for Q in Qs]
                        Pg=proj(geo_merge(Qs,ws,rp)); Pc=proj(concat_qr(Qs,rp)); Pr=proj(rand_orth(d,rp))
                        a,b,c=fobj(Pg,Ps,ws),fobj(Pc,Ps,ws),fobj(Pr,Ps,ws)
                        fg+=a; fc+=b; fr+=c; wins+= (a<=b+1e-6 and a<=c+1e-6)
                        # closed-form: f(P*) = Σw(rp+r) - 2 Σ_top-rp λ(M)
                        C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); ev=torch.linalg.eigvalsh(C@C.T)
                        cf=sum(w*(rp+r) for w in ws)-2*ev[-rp:].sum().item(); cdiff+=abs(cf-a)
                    print(f"{d:>5}{k:>4}{r:>4}{rp:>8}{wins/T*100:>6.0f}%{fg/T:>9.2f}{fc/T:>9.2f}{fr/T:>9.2f}{cdiff/T:>9.1e}")
                    rows.append({"d":d,"k":k,"r":r,"rprime":rp,"win_pct":round(wins/T*100,1),
                                 "f_geo":round(fg/T,3),"f_concatqr":round(fc/T,3),"f_random":round(fr/T,3),
                                 "closed_form_err":float(cdiff/T)})
    json.dump(rows,open(f"{RES}/ablation_numeric_scale.json","w"),indent=2)
    overall_win=sum(r["win_pct"] for r in rows)/len(rows)
    print(f"\n  overall GeoMerge optimality win-rate across {len(rows)} configs: {overall_win:.1f}%")
    print(f"  metrics -> {RES}/ablation_numeric_scale.json\nDONE")
if __name__=="__main__": main()
