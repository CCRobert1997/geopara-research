#!/usr/bin/env python3
"""Round 5 · E3 — composition BREADTH + robustness (turn "+0.38 on one triple" into a distribution).

24 PRE-REGISTERED concept combos (10 obj+obj, 8 content+style, 4 k=3, 2 k=4), tight budget r'=4, 24 seeds,
GeoMerge vs γ-cap, SAME Qᵢ. Reports per-combo paired Δ (all-present) + seed-bootstrap CI, and the AGGREGATE
over combos (mean Δ + combo-bootstrap CI) — the number that decides E3. Also worst-concept CLIP-I per combo.
MEASURED; honest; counterexamples reported; criterion pre-registered (no post-hoc moving).

PRE-REGISTERED E3 GO: GeoMerge wins worst-case all-present on a CLEAR MAJORITY of combos (>60%) AND the
aggregate 95% CI (over combos) excludes 0. Else E3 = NOT robust (honest NO-GO for this regime).
Out: results/r5_e3_composition.json
"""
import sys, os, json, random, statistics, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
R=8; SUFFIX="indep"; NSEED=24; RP=4; random.seed(0)
CONC={
 "dog":dict(ref="data/dog",obj="a dog",cls="dog"),
 "sunglasses":dict(ref="data/pink_sunglasses",obj="sunglasses",cls="sunglasses"),
 "backpack":dict(ref="data/backpack",obj="a backpack",cls="backpack"),
 "teapot":dict(ref="data/teapot",obj="a teapot",cls="teapot"),
 "candle":dict(ref="data/candle",obj="a candle",cls="candle"),
 "rc_car":dict(ref="data/rc_car",obj="a toy car",cls="toy car"),
 "watercolor":dict(ref="data/style_watercolor",obj="a watercolor painting",cls="watercolor",style=True),
 "sketch":dict(ref="data/style_sketch",obj="a pencil sketch",cls="pencil sketch",style=True),
}
def cl(n): return CONC[n]["cls"]
# 24 PRE-REGISTERED combos
COMBOS=( [["dog","sunglasses"],["dog","backpack"],["dog","teapot"],["dog","candle"],
         ["sunglasses","backpack"],["sunglasses","teapot"],["backpack","teapot"],
         ["teapot","candle"],["rc_car","backpack"],["rc_car","sunglasses"]]
       + [["dog","watercolor"],["dog","sketch"],["teapot","watercolor"],["teapot","sketch"],
          ["backpack","watercolor"],["sunglasses","watercolor"],["candle","sketch"],["rc_car","watercolor"]]
       + [["dog","sunglasses","backpack"],["dog","sunglasses","teapot"],["dog","teapot","candle"],["sunglasses","backpack","teapot"]]
       + [["dog","sunglasses","backpack","teapot"],["dog","teapot","candle","sunglasses"]] )
def prompt(names):
    if any(CONC[n].get("style") for n in names) and len(names)==2:
        o=[n for n in names if not CONC[n].get("style")][0]; s=[n for n in names if CONC[n].get("style")][0]
        return f"a sks {cl(o)} in sks {cl(s)} style"
    return "a photo of "+", ".join(f"sks {cl(n)}" for n in names)+", all clearly in frame"
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def boot_ci(vals,B=4000):
    n=len(vals); ms=sorted(sum(vals[random.randrange(n)] for _ in range(n))/n for _ in range(B))
    return round(ms[int(.025*B)],3), round(ms[int(.975*B)],3)
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    ad=P.inject(pipe.unet,R,mode="vanilla"); rc={}
    def refs(n):
        if n not in rc: rc[n]=M.load_folder(f"{G}/{CONC[n]['ref']}")
        return rc[n]
    def run(names,Q0,layers,pr,fn):
        P.set_Qs(ad,{L:fn([Q0[n][L] for n in names]) for L in layers})
        ims=[pipe(pr,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.5,
                  generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in range(1,NSEED+1)]
        flags=[1 if all(M.presence(im,CONC[n]['obj'])>0.5 for n in names) else 0 for im in ims]
        worst_ci=min(M.clip_i(ims,refs(n)) for n in names)
        return flags, round(worst_ci,3)
    rows=[]
    for names in COMBOS:
        if not all(os.path.exists(f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt") for n in names): print("[skip]",names); continue
        k=len(names); pr=prompt(names)
        Q0={n:torch.load(f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt",map_location='cpu')['Qs'] for n in names}
        layers=[L for L in Q0[names[0]] if all(L in Q0[n] for n in names)]
        gflag,gworst=run(names,Q0,layers,pr,lambda Qs:geo_merge(Qs,[1]*k,RP))
        cflag,cworst=run(names,Q0,layers,pr,lambda Qs:gamma_cap(Qs,RP))
        dpair=[a-b for a,b in zip(gflag,cflag)]; md=round(sum(dpair)/len(dpair),3); lo,hi=boot_ci(dpair)
        row={"concepts":names,"k":k,"prompt":pr,
             "geo_allpresent":round(sum(gflag)/len(gflag),3),"gcap_allpresent":round(sum(cflag)/len(cflag),3),
             "delta_allpresent":md,"ci95_allpresent":[lo,hi],"sig":(lo>0 or hi<0),
             "geo_worst_clipi":gworst,"gcap_worst_clipi":cworst,"delta_worst_clipi":round(gworst-cworst,3)}
        rows.append(row)
        print(f"  {'+'.join(names):34s} ap Δ={md:+.3f} CI[{lo:+.3f},{hi:+.3f}]{' SIG' if row['sig'] else ''}  worstCLIPi Δ={row['delta_worst_clipi']:+.3f}",flush=True)
    # aggregate over combos
    ap=[r["delta_allpresent"] for r in rows]; wi=[r["delta_worst_clipi"] for r in rows]
    apm=round(statistics.mean(ap),3); aplo,aphi=boot_ci(ap); wim=round(statistics.mean(wi),3); wilo,wihi=boot_ci(wi)
    win=sum(1 for x in ap if x>0); winfrac=round(win/len(ap),3)
    go=(winfrac>0.60 and aplo>0)
    summary={"n_combos":len(rows),"rprime":RP,"nseed":NSEED,
             "allpresent_aggregate_delta":apm,"allpresent_aggregate_ci95":[aplo,aphi],
             "frac_combos_geo_wins_allpresent":winfrac,"sig_positive_combos":sum(r["sig"] and r["delta_allpresent"]>0 for r in rows),
             "sig_negative_combos":sum(r["sig"] and r["delta_allpresent"]<0 for r in rows),
             "worst_clipi_aggregate_delta":wim,"worst_clipi_aggregate_ci95":[wilo,wihi],
             "E3_GO":go,"criterion":">60% combos win AND aggregate all-present 95% CI excludes 0"}
    json.dump({"rows":rows,"summary":summary},open(f"{G}/results/r5_e3_composition.json","w"),indent=2)
    print(f"\n==== E3 AGG: all-present Δ={apm:+.3f} CI[{aplo:+.3f},{aphi:+.3f}] | combos won {win}/{len(ap)} ({winfrac:.0%}) | "
          f"worstCLIPi Δ={wim:+.3f} CI[{wilo:+.3f},{wihi:+.3f}] ====")
    print(f"==== E3 {'GO' if go else 'NO-GO'} (criterion: >60% win AND agg CI excludes 0) ====")
    print("E3_DONE")
if __name__=="__main__": main()
