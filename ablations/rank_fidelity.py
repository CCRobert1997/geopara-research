#!/usr/bin/env python3
"""PHASE4 §K — rank-vs-fidelity curve. EVALUATE existing ckpts at r∈{4,8,16} (no retrain):
sample HQ + CLIP-I/DINO-I/CLIP-T. Shows fidelity scaling with reductive rank. MEASURED. system=GeoPaRa."""
import sys, os, json, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
CONC={"dog":("a photo of sks dog","data/dog"),"sunglasses":("a photo of sks sunglasses","data/pink_sunglasses"),
      "backpack":("a photo of sks backpack","data/backpack"),"teapot":("a photo of sks teapot","data/teapot")}
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    out={}
    for name,(prompt,ddir) in CONC.items():
        refs=M.load_folder(f"{G}/{ddir}"); out[name]={}
        for r in [4,8,16]:
            ck=f"{G}/ckpts/{name}_r{r}.pt"
            if not os.path.exists(ck): print(f"[skip] {name} r{r}"); continue
            d=torch.load(ck,map_location="cpu"); ad=P.inject(pipe.unet,d["rank"],mode="vanilla"); P.set_Qs(ad,d["Qs"])
            sm=[pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,
                     generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in range(3)]
            ci=round(M.clip_i(sm,refs),3); di=round(M.dino_i(sm,refs) or 0,3); ct=round(M.clip_t(sm,prompt),3)
            out[name][f"r{r}"]={"clip_i":ci,"dino_i":di,"clip_t":ct}
            print(f"  {name} r{r}: CLIP-I={ci} DINO-I={di} CLIP-T={ct}",flush=True)
            pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    json.dump(out,open(f"{G}/results/rank_fidelity.json","w"),indent=2); print("RANK_FIDELITY_DONE")
if __name__=="__main__": main()
