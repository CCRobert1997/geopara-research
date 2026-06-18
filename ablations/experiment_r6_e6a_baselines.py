#!/usr/bin/env python3
"""Round 6 · E6a — NON-STRAWMAN same-family baselines (answers cold-review W3).

W3: headline baseline γ-cap = hard concat+QR+truncate, so worst-concept energy ≈0 by construction → "GeoMerge
beats γ-cap" is near-tautological. Reviewer asked for BALANCED same-family baselines (allocate budget per
concept first / soft-union), TUNED to their best. So: same trained Qᵢ, tight budget r'<Σrᵢ, 4 ways to synthesize
a rank-r' subspace from {Qᵢ}:
  1. gamma_cap   — concat+QR+truncate (hard, reference lower bound)
  2. proportional — give each concept r'/k of its own top directions, then orthonormalize the union (the
                    "allocate-then-truncate" the reviewer named)
  3. roundrobin  — greedy energy-balanced: repeatedly add the best new direction from the CURRENTLY-STARVED
                    concept (the strongest hand-balancing heuristic; specifically avoids starving any concept)
  4. geomerge    — ours, closed-form optimal: top-r'(Σ QᵢQᵢᵀ)
Honest battleground = OUT-OF-OBJECTIVE image metrics: worst-concept DINO-I + all-present (γcap/geomerge home
turf = captured energy, reported but not touted). Paired bootstrap 95% CI over combos. MEASURED; no straw-men
(balanced baselines given their best); pre-registered, judged as written.

PRE-REGISTERED: E6a GO-strong = GeoMerge beats the BEST balanced baseline (max of proportional/roundrobin) on
worst-DINO / all-present, aggregate 95% CI excludes 0, wins majority of combos → optimality matters beyond
balancing (W3 resolved upward). Else parity → honest downgrade ("optimal+tuning-free member of the balanced
family; image gain over hand-balancing is small") — STILL a non-strawman answer to W3.
Out: results/r6_e6a_baselines.json
"""
import sys, os, json, random, statistics, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
R=8; SUFFIX="indep"; RP=4; NS_COMPOSE=12; NS_PC=4; random.seed(0)
CONC={
 "dog":dict(ref="data/dog",obj="a dog",cls="dog"),"sunglasses":dict(ref="data/pink_sunglasses",obj="sunglasses",cls="sunglasses"),
 "backpack":dict(ref="data/backpack",obj="a backpack",cls="backpack"),"teapot":dict(ref="data/teapot",obj="a teapot",cls="teapot"),
 "candle":dict(ref="data/candle",obj="a candle",cls="candle"),"rc_car":dict(ref="data/rc_car",obj="a toy car",cls="toy car"),
 "watercolor":dict(ref="data/style_watercolor",obj="a watercolor painting",cls="watercolor",style=True),
 "sketch":dict(ref="data/style_sketch",obj="a pencil sketch",cls="pencil sketch",style=True)}
def cl(n): return CONC[n]["cls"]
COMBOS=[["dog","sunglasses"],["dog","backpack"],["sunglasses","teapot"],["rc_car","backpack"],["teapot","candle"],
        ["dog","watercolor"],["teapot","sketch"],["sunglasses","watercolor"],
        ["dog","sunglasses","teapot"],["dog","teapot","candle"],
        ["dog","sunglasses","backpack","teapot"],["dog","teapot","candle","sunglasses"]]
def cprompt(names):
    if len(names)==2 and any(CONC[n].get("style") for n in names):
        o=[n for n in names if not CONC[n].get("style")][0]; s=[n for n in names if CONC[n].get("style")][0]
        return f"a sks {cl(o)} in sks {cl(s)} style"
    return "a photo of "+", ".join(f"sks {cl(n)}" for n in names)+", all clearly in frame"
def pprompt(n):
    return (f"an artwork in sks style") if CONC[n].get("style") else f"a photo of sks {cl(n)}"
# ---- 4 merge methods: {Qᵢ}(each out×rᵢ orthonormal) -> Q_merged (out×r') orthonormal ----
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,rp):
    U,_,_=torch.linalg.svd(torch.cat(Qs,dim=1),full_matrices=False); return U[:,:rp]
def proportional(Qs,rp):
    k=len(Qs); base=rp//k; rem=rp-base*k; cols=[]
    for i,Q in enumerate(Qs):
        m=min(base+(1 if i<rem else 0), Q.shape[1])
        if m>0: cols.append(Q[:,:m])
    return torch.linalg.qr(torch.cat(cols,dim=1)).Q[:,:rp]
def roundrobin(Qs,rp):
    chosen=[]
    for _ in range(rp):
        if chosen:
            B=torch.linalg.qr(torch.stack(chosen,dim=1)).Q
            caps=[(torch.linalg.matrix_norm(B.t()@Q)**2/Q.shape[1]).item() for Q in Qs]
        else:
            B=None; caps=[0.0]*len(Qs)
        i=min(range(len(Qs)),key=lambda j:caps[j])          # most-starved concept
        Q=Qs[i]
        if B is None: v=Q[:,0]
        else:
            resid=Q-B@(B.t()@Q); nrm=resid.norm(dim=0); v=resid[:,int(nrm.argmax())]   # its best new direction
        chosen.append(v/v.norm().clamp_min(1e-8))
    return torch.linalg.qr(torch.stack(chosen,dim=1)).Q[:,:rp]
METHODS={"gamma_cap":gamma_cap,"proportional":proportional,"roundrobin":roundrobin,"geomerge":geo_merge}
def cap(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def boot_ci(vals,B=4000):
    n=len(vals); ms=sorted(sum(vals[random.randrange(n)] for _ in range(n))/n for _ in range(B)); return round(ms[int(.025*B)],3),round(ms[int(.975*B)],3)
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True); pipe.set_progress_bar_config(disable=True)
    ad=P.inject(pipe.unet,R,mode="vanilla"); rc={}
    def refs(n):
        if n not in rc: rc[n]=M.load_folder(f"{G}/{CONC[n]['ref']}")
        return rc[n]
    def render(prompt,ns):
        return [pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.5,generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in range(1,ns+1)]
    rows=[]
    for names in COMBOS:
        if not all(os.path.exists(f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt") for n in names): print("[skip]",names); continue
        k=len(names); Q={n:torch.load(f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt",map_location="cpu")["Qs"] for n in names}
        layers=[L for L in Q[names[0]] if all(L in Q[n] for n in names)]; cp=cprompt(names)
        rec={"concepts":names,"k":k,"prompt":cp,"methods":{}}
        for mname,fn in METHODS.items():
            merged={L:fn([Q[n][L] for n in names],RP) for L in layers}
            P.set_Qs(ad,merged)
            ims=render(cp,NS_COMPOSE)
            ap=sum(1 for im in ims if all(M.presence(im,CONC[n]["obj"])>0.5 for n in names))/len(ims)
            # worst-concept DINO-I: render each concept's own prompt under the merged adapter
            wd=1e9
            for n in names:
                pim=render(pprompt(n),NS_PC); di=M.dino_i(pim,refs(n)) or 0; wd=min(wd,di)
            wc=min(sum(cap(merged[L],Q[n][L]) for L in layers)/len(layers) for n in names)  # worst captured (CPU)
            rec["methods"][mname]={"all_present":round(ap,3),"worst_dino":round(wd,3),"worst_captured":round(wc,3)}
            print(f"  {'+'.join(names):30s} {mname:12s}: ap={ap:.3f} worstDINO={wd:.3f} worstCap={wc:.3f}",flush=True)
        rows.append(rec)
    # aggregate: GeoMerge vs BEST balanced baseline (max of proportional/roundrobin), per combo
    def bb(m,key): return max(m["proportional"][key],m["roundrobin"][key])
    d_ap=[r["methods"]["geomerge"]["all_present"]-bb(r["methods"],"all_present") for r in rows]
    d_wd=[r["methods"]["geomerge"]["worst_dino"]-bb(r["methods"],"worst_dino") for r in rows]
    aplo,aphi=boot_ci(d_ap); wdlo,wdhi=boot_ci(d_wd)
    win_ap=sum(1 for x in d_ap if x>0); win_wd=sum(1 for x in d_wd if x>0)
    go=(aplo>0 and win_ap/len(d_ap)>0.5) or (wdlo>0 and win_wd/len(d_wd)>0.5)
    summary={"n_combos":len(rows),"rp":RP,
        "geo_vs_bestbalanced_allpresent_meanDelta":round(statistics.mean(d_ap),3),"allpresent_ci95":[aplo,aphi],"allpresent_geo_wins":f"{win_ap}/{len(d_ap)}",
        "geo_vs_bestbalanced_worstDINO_meanDelta":round(statistics.mean(d_wd),3),"worstDINO_ci95":[wdlo,wdhi],"worstDINO_geo_wins":f"{win_wd}/{len(d_wd)}",
        "E6a":"GO-strong" if go else "parity",
        "note":"GeoMerge vs best-of(proportional,roundrobin); captured energy is geomerge home-turf (reported, not touted)"}
    json.dump({"rows":rows,"summary":summary},open(f"{G}/results/r6_e6a_baselines.json","w"),indent=2)
    print(f"\n==== E6a: vs BEST balanced baseline | all-present Δ={summary['geo_vs_bestbalanced_allpresent_meanDelta']:+.3f} CI[{aplo:+.3f},{aphi:+.3f}] win {win_ap}/{len(d_ap)} | worstDINO Δ={summary['geo_vs_bestbalanced_worstDINO_meanDelta']:+.3f} CI[{wdlo:+.3f},{wdhi:+.3f}] win {win_wd}/{len(d_wd)} ====")
    print(f"==== E6a {summary['E6a']} ====\nE6A_DONE")
if __name__=="__main__": main()
