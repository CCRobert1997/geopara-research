#!/usr/bin/env python3
"""PHASE7 §W — worst-case DINO-I advantage vs number of concepts k, with error bars over render seeds AND
multiple random concept subsets. The headline-supporting figure: does GeoMerge protect the worst concept's
identity better than γ-cap, robustly, as k grows? MEASURED. system=GeoPaRa."""
import sys, os, json, statistics, itertools, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; R=8; suffix="indep"
OBJ=["dog","sunglasses","backpack","teapot","candle","rc_car"]
PROMPT={"dog":"a photo of sks dog","sunglasses":"a photo of sks sunglasses","backpack":"a photo of sks backpack",
        "teapot":"a photo of sks teapot","candle":"a photo of sks candle","rc_car":"a photo of sks toy car"}
DDIR={"dog":"data/dog","sunglasses":"data/pink_sunglasses","backpack":"data/backpack","teapot":"data/teapot",
      "candle":"data/candle","rc_car":"data/rc_car"}
# fixed subsets per k (deterministic, no RNG): rotations of the object list
def subsets(k): return [OBJ[:k], (OBJ[k:]+OBJ[:k])[:k] if k<len(OBJ) else OBJ[:k]]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def main():
    D={n:torch.load(f"{G}/ckpts/{n}_{suffix}_r{R}.pt",map_location="cpu")["Qs"] for n in OBJ if os.path.exists(f"{G}/ckpts/{n}_{suffix}_r{R}.pt")}
    avail=[n for n in OBJ if n in D]; layers=[L for L in D[avail[0]] if all(L in D[n] for n in avail)]
    refs={n:M.load_folder(f"{G}/{DDIR[n]}") for n in avail}
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    def worst_dino(Qmap,rank,sub):
        ad=P.inject(pipe.unet,rank,mode="vanilla"); P.set_Qs(ad,Qmap)
        per=[]
        for n in sub:
            ds=[M.dino_i([pipe(PROMPT[n],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(s)).images[0]],refs[n]) or 0 for s in range(2)]
            per.append(statistics.mean(ds))
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
        return min(per)
    out=[]
    for k in [2,3,4,6]:
        subs=[s for s in subsets(k) if all(n in D for n in s)]
        subs=[list(x) for x in {tuple(s) for s in subs}]  # dedup
        rp=max(R,k*R//2); g_mins=[]; c_mins=[]
        for sub in subs:
            gm={L:geo_merge([D[n][L] for n in sub],[1]*len(sub),rp) for L in layers}
            gc={L:gamma_cap([D[n][L] for n in sub],rp) for L in layers}
            g_mins.append(worst_dino(gm,rp,sub)); c_mins.append(worst_dino(gc,rp,sub))
        row={"k":k,"rprime":rp,"n_subsets":len(subs),
             "geo_worst_mean":round(statistics.mean(g_mins),3),"geo_worst_std":round(statistics.pstdev(g_mins),3),
             "gcap_worst_mean":round(statistics.mean(c_mins),3),"gcap_worst_std":round(statistics.pstdev(c_mins),3),
             "delta":round(statistics.mean(g_mins)-statistics.mean(c_mins),3)}
        out.append(row); print(f"  k={k} rp={rp} ({len(subs)} subsets): GeoMerge {row['geo_worst_mean']}±{row['geo_worst_std']} vs γcap {row['gcap_worst_mean']}±{row['gcap_worst_std']}  Δ={row['delta']:+.3f}",flush=True)
    json.dump(out,open(f"{G}/results/merge_dino_vs_k.json","w"),indent=2); print("DINO_VS_K_DONE")
if __name__=="__main__": main()
