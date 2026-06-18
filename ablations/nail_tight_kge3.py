#!/usr/bin/env python3
"""Nail down the TIGHT-BUDGET k≥3 starvation regime (the only claimed regime).

R4b's k=3 OVERALL mean is slightly negative (loose budgets are floored/noisy) — but the claim is the
edge UNDER TIGHT BUDGET. So pin the tight subset with many seeds + paired bootstrap CIs. ALL k=3 and k=4
tasks (no winner-picking). Tight budgets: k=3 r'∈{4,6}, k=4 r'∈{4,8}; PRIMARY claim = r'=4.
Paired Δ per seed (geo all-present − γcap all-present, same seed). MEASURED; honest; reports whatever it is.
Out: results/nail_tight_kge3.json
"""
import sys, os, json, random, statistics, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
R=8; SUFFIX="indep"; NSEED=24; random.seed(0)
CLS={"dog":"dog","sunglasses":"sunglasses","backpack":"backpack","teapot":"teapot","candle":"candle","rc_car":"toy car"}
OBJ={"dog":"a dog","sunglasses":"sunglasses","backpack":"a backpack","teapot":"a teapot","candle":"a candle","rc_car":"a toy car"}
K3=[("dog","sunglasses","backpack"),("dog","teapot","candle"),("dog","sunglasses","teapot"),
    ("sunglasses","backpack","teapot"),("rc_car","backpack","candle")]
K4=[("dog","sunglasses","backpack","teapot"),("dog","teapot","candle","sunglasses")]
TASKS=[("k3",list(t),[4,6]) for t in K3]+[("k4",list(t),[4,8]) for t in K4]
def prompt(names): return "a photo of "+", ".join(f"sks {CLS[n]}" for n in names)+", all clearly in frame"
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def boot_ci(vals, B=3000):
    n=len(vals); means=[]
    for _ in range(B):
        s=[vals[random.randrange(n)] for _ in range(n)]; means.append(sum(s)/n)
    means.sort(); return round(means[int(.025*B)],3), round(means[int(.975*B)],3)
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    ad=P.inject(pipe.unet,R,mode="vanilla")
    def render_flags(merged, prompt_, names):
        P.set_Qs(ad,merged); flags=[]
        for s in range(1,NSEED+1):
            im=pipe(prompt_,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.5,
                    generator=torch.Generator("cuda").manual_seed(s)).images[0]
            flags.append(1 if all(M.presence(im,OBJ[n])>0.5 for n in names) else 0)
        return flags
    out=[]
    for kind,names,budgets in TASKS:
        Q={n:torch.load(f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt",map_location="cpu")["Qs"] for n in names}
        layers=[L for L in Q[names[0]] if all(L in Q[n] for n in names)]; k=len(names); pr=prompt(names)
        for rp in budgets:
            gm=render_flags({L:geo_merge([Q[n][L] for n in names],[1]*k,rp) for L in layers},pr,names)
            gc=render_flags({L:gamma_cap([Q[n][L] for n in names],rp) for L in layers},pr,names)
            dpair=[a-b for a,b in zip(gm,gc)]                 # paired per-seed Δ ∈ {-1,0,1}
            md=round(sum(dpair)/len(dpair),3); lo,hi=boot_ci(dpair)
            row={"kind":kind,"concepts":names,"rprime":rp,
                 "geo_rate":round(sum(gm)/len(gm),3),"gcap_rate":round(sum(gc)/len(gc),3),
                 "delta":md,"ci95":[lo,hi],"sig":(lo>0 or hi<0),"nseed":NSEED}
            out.append(row)
            print(f"  {kind} {'+'.join(names):28s} r'={rp:2d}: geo={row['geo_rate']:.3f} gcap={row['gcap_rate']:.3f} Δ={md:+.3f} CI[{lo:+.3f},{hi:+.3f}] {'SIG' if row['sig'] else 'ns'}",flush=True)
    # subset stats at the PRIMARY tight budget r'=4
    prim=[r for r in out if r["rprime"]==4]
    task_deltas=[r["delta"] for r in prim]
    smean=round(statistics.mean(task_deltas),3); slo,shi=boot_ci(task_deltas)
    pos=sum(1 for r in prim if r["delta"]>0); sigpos=sum(1 for r in prim if r["sig"] and r["delta"]>0); signeg=sum(1 for r in prim if r["sig"] and r["delta"]<0)
    summary={"primary_budget":"r'=4","n_tasks":len(prim),"subset_mean_delta":smean,"subset_ci95":[slo,shi],
             "tasks_positive":pos,"tasks_sig_positive":sigpos,"tasks_sig_negative":signeg}
    json.dump({"rows":out,"summary_rprime4":summary},open(f"{G}/results/nail_tight_kge3.json","w"),indent=2)
    print(f"\n==== TIGHT r'=4 subset ({len(prim)} tasks): mean Δ={smean:+.3f} CI[{slo:+.3f},{shi:+.3f}] | "
          f"+:{pos}/{len(prim)} sig+:{sigpos} sig-:{signeg} ====")
    print("NAIL_DONE")
if __name__=="__main__": main()
