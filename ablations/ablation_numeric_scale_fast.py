#!/usr/bin/env python3
"""§H FAST/capped fallback — geo_merge optimality at scale, fewer trials + capped threads so it finishes
quickly even under CPU contention. MEASURED numerically. system=GeoPaRa."""
import json, random, torch
torch.set_num_threads(6); random.seed(0); torch.manual_seed(0)
RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"
def rand_orth(d,r): return torch.linalg.qr(torch.randn(d,r)).Q
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def concat_qr(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def proj(Q): return Q@Q.T
def fobj(P,Ps,ws): return sum(w*torch.linalg.matrix_norm(P-Pi)**2 for Pi,w in zip(Ps,ws)).item()
def main():
    rows=[]; T=25
    print("# geo_merge optimality at scale (FAST, MEASURED)")
    for d in [64,256,512]:
        for k in [2,3,5,8]:
            for r in [4,8]:
                for rp in sorted(set([r,2*r,max(r,k*r//2)])):
                    if rp>k*r: continue
                    wins=0; fg=fc=fr=0.0; cdiff=0.0
                    for _ in range(T):
                        Qs=[rand_orth(d,r) for _ in range(k)]; ws=[random.uniform(0.5,2) for _ in range(k)]
                        Ps=[proj(Q) for Q in Qs]
                        Pg=proj(geo_merge(Qs,ws,rp)); Pc=proj(concat_qr(Qs,rp)); Pr=proj(rand_orth(d,rp))
                        a,b,c=fobj(Pg,Ps,ws),fobj(Pc,Ps,ws),fobj(Pr,Ps,ws)
                        fg+=a; fc+=b; fr+=c; wins+=(a<=b+1e-6 and a<=c+1e-6)
                        C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); ev=torch.linalg.eigvalsh(C@C.T)
                        cf=sum(w*(rp+r) for w in ws)-2*ev[-rp:].sum().item(); cdiff+=abs(cf-a)
                    rows.append({"d":d,"k":k,"r":r,"rprime":rp,"win_pct":round(wins/T*100,1),
                                 "f_geo":round(fg/T,3),"f_concatqr":round(fc/T,3),"f_random":round(fr/T,3),
                                 "closed_form_err":float(cdiff/T)})
                    print(f"  d{d} k{k} r{r} rp{rp}: win {wins/T*100:.0f}%  f_geo {fg/T:.2f} f_cat {fc/T:.2f} cfErr {cdiff/T:.1e}",flush=True)
    win=sum(r["win_pct"] for r in rows)/len(rows); cf=max(r["closed_form_err"] for r in rows)
    json.dump({"rows":rows,"overall_win_pct":round(win,1),"max_closed_form_err":cf},open(f"{RES}/ablation_numeric_scale_fast.json","w"),indent=2)
    print(f"\n  overall win-rate {win:.1f}% over {len(rows)} configs; max closed-form err {cf:.2e}\nFAST_DONE")
if __name__=="__main__": main()
