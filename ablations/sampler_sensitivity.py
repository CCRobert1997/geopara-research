#!/usr/bin/env python3
"""PHASE5 §S — sampler robustness. For one concept (dog, rank 8), sweep guidance∈{5,7,9} × steps∈{30,40,50}
and report CLIP-I / CLIP-T. Shows fidelity is stable across sampling settings (the metrics aren't a
sampler artifact). MEASURED. system=GeoPaRa."""
import sys, os, json, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
PROMPT="a photo of sks dog"; DDIR="data/dog"
def main():
    d=torch.load(f"{G}/ckpts/dog_r8.pt",map_location="cpu"); refs=M.load_folder(f"{G}/{DDIR}")
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    ad=P.inject(pipe.unet,d["rank"],mode="vanilla"); P.set_Qs(ad,d["Qs"])
    out=[]
    for g in [5.0,7.0,9.0]:
        for st in [30,40,50]:
            sm=[pipe(PROMPT,negative_prompt=NEG,num_inference_steps=st,guidance_scale=g,generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in range(2)]
            ci=round(M.clip_i(sm,refs),3); ct=round(M.clip_t(sm,PROMPT),3)
            out.append({"guidance":g,"steps":st,"clip_i":ci,"clip_t":ct})
            print(f"  guidance={g} steps={st}: CLIP-I={ci} CLIP-T={ct}",flush=True)
    cis=[r["clip_i"] for r in out]
    print(f"  => CLIP-I range [{min(cis)},{max(cis)}] spread {round(max(cis)-min(cis),3)}",flush=True)
    json.dump(out,open(f"{G}/results/sampler_sensitivity.json","w"),indent=2); print("SAMPLER_SENS_DONE")
if __name__=="__main__": main()
