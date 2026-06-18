#!/usr/bin/env python3
"""PHASE5 §Q — render-seed variance (error bars) on the headline merge metrics. Re-render the k=4
GeoMerge vs γ-cap merge over 4 render seeds; report CLIP-I/DINO-I mean±std per concept. Confirms §C/§D
are not seed-cherry-picked. MEASURED. system=GeoPaRa."""
import sys, os, json, statistics, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; R=8; rp=16; suffix="indep"
NAMES=["dog","sunglasses","backpack","teapot"]
PROMPT={"dog":"a photo of sks dog","sunglasses":"a photo of sks sunglasses","backpack":"a photo of sks backpack","teapot":"a photo of sks teapot"}
DDIR={"dog":"data/dog","sunglasses":"data/pink_sunglasses","backpack":"data/backpack","teapot":"data/teapot"}
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def main():
    D={n:torch.load(f"{G}/ckpts/{n}_{suffix}_r{R}.pt",map_location="cpu")["Qs"] for n in NAMES}
    layers=[L for L in D["dog"] if all(L in D[n] for n in NAMES)]
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    refs={n:M.load_folder(f"{G}/{DDIR[n]}") for n in NAMES}
    out={}
    for method,fn in [("geo",lambda Qs:geo_merge(Qs,[1]*len(NAMES),rp)),("gcap",lambda Qs:gamma_cap(Qs,rp))]:
        merged={L:fn([D[n][L] for n in NAMES]) for L in layers}
        ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged)
        for n in NAMES:
            cis=[]; dis=[]
            for s in range(4):
                im=pipe(PROMPT[n],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(s)).images[0]
                cis.append(M.clip_i([im],refs[n])); dis.append(M.dino_i([im],refs[n]) or 0)
            out.setdefault(n,{})[method]={"clip_i":round(statistics.mean(cis),3),"clip_i_std":round(statistics.pstdev(cis),3),
                                          "dino_i":round(statistics.mean(dis),3),"dino_i_std":round(statistics.pstdev(dis),3)}
            print(f"  {method} {n}: CLIP-I {out[n][method]['clip_i']}±{out[n][method]['clip_i_std']}  DINO-I {out[n][method]['dino_i']}±{out[n][method]['dino_i_std']}",flush=True)
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    json.dump(out,open(f"{G}/results/merge_seed_variance.json","w"),indent=2); print("MERGE_SEED_VARIANCE_DONE")
if __name__=="__main__": main()
