#!/usr/bin/env python3
"""PHASE4 §M — editability (CLIP-T) under merge. Does compressing k concepts into a rank budget hurt
text-following? Measure CLIP-T on a held-out edit prompt for single vs GeoMerge-merged (k=2,4) vs γ-cap.
MEASURED. system=GeoPaRa."""
import sys, os, json, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
suffix="indep"; R=8
EDIT={"dog":["sks dog on the beach","sks dog wearing a santa hat"],
      "sunglasses":["sks sunglasses on a wooden table"]}
NAMES=["dog","sunglasses","backpack","teapot"]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def main():
    D={n:torch.load(f"{G}/ckpts/{n}_{suffix}_r{R}.pt",map_location="cpu") for n in NAMES if os.path.exists(f"{G}/ckpts/{n}_{suffix}_r{R}.pt")}
    layers=[L for L in D["dog"]["Qs"] if all(L in D[n]["Qs"] for n in D)]
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    def render_clipt(Qmap,rank,prompts):
        ad=P.inject(pipe.unet,rank,mode="vanilla"); P.set_Qs(ad,Qmap)
        sm=[pipe(p,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0] for p in prompts]
        ct=round(sum(M.clip_t([im],p) for im,p in zip(sm,prompts))/len(prompts),3)
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
        return ct
    out={}
    for concept,prompts in EDIT.items():
        if concept not in D: continue
        row={}
        row["single"]=render_clipt({L:D[concept]["Qs"][L] for L in layers},R,prompts)
        for k in [2,4]:
            sub=NAMES[:k]
            if concept not in sub or any(n not in D for n in sub): continue
            geo={L:geo_merge([D[n]["Qs"][L] for n in sub],[1]*k,k*R//2) for L in layers}
            gc ={L:gamma_cap([D[n]["Qs"][L] for n in sub],k*R//2) for L in layers}
            row[f"geo_k{k}"]=render_clipt(geo,k*R//2,prompts)
            row[f"gcap_k{k}"]=render_clipt(gc,k*R//2,prompts)
        out[concept]=row; print(f"  {concept}: {row}",flush=True)
    json.dump(out,open(f"{G}/results/edit_under_merge.json","w"),indent=2); print("EDIT_UNDER_MERGE_DONE")
if __name__=="__main__": main()
