#!/usr/bin/env python3
"""PHASE5 §R — 3-concept weighted GeoMerge control. Merge dog+sunglasses+backpack at budget r'=12;
sweep w_dog while w_others=1, measure captured energy + CLIP-I per concept. Extends §F (k=2) to k=3:
the weight knob trades subspace allocation predictably. MEASURED. system=GeoPaRa."""
import sys, os, json, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; R=8; rp=12; suffix="indep"
NAMES=["dog","sunglasses","backpack"]
PROMPT={"dog":"a photo of sks dog","sunglasses":"a photo of sks sunglasses","backpack":"a photo of sks backpack"}
DDIR={"dog":"data/dog","sunglasses":"data/pink_sunglasses","backpack":"data/backpack"}
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def cap(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def main():
    D={n:torch.load(f"{G}/ckpts/{n}_{suffix}_r{R}.pt",map_location="cpu")["Qs"] for n in NAMES}
    layers=[L for L in D["dog"] if all(L in D[n] for n in NAMES)]
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    refs={n:M.load_folder(f"{G}/{DDIR[n]}") for n in NAMES}
    out=[]
    for wdog in [0.25,0.5,1.0,2.0,4.0]:
        ws=[wdog,1.0,1.0]
        merged={L:geo_merge([D[n][L] for n in NAMES],ws,rp) for L in layers}
        capE={n:round(sum(cap(merged[L],D[n][L]) for L in layers)/len(layers),3) for n in NAMES}
        ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged)
        ciE={}
        for n in NAMES:
            im=pipe(PROMPT[n],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0]
            ciE[n]=round(M.clip_i([im],refs[n]),3)
        out.append({"w_dog":wdog,"captured":capE,"clip_i":ciE})
        print(f"  w_dog={wdog}: captured {capE}  CLIP-I {ciE}",flush=True)
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    json.dump(out,open(f"{G}/results/weighted_k3.json","w"),indent=2); print("WEIGHTED_K3_DONE")
if __name__=="__main__": main()
