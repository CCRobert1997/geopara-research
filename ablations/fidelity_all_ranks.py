#!/usr/bin/env python3
"""PHASE8 §K2 — full fidelity matrix: every available concept × every available rank ckpt, CLIP-I/DINO-I.
Comprehensive single-concept appendix table. EVALUATE existing ckpts (no retrain). MEASURED. system=GeoPaRa."""
import sys, os, json, glob, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
CONC={"dog":("a photo of sks dog","data/dog"),"sunglasses":("a photo of sks sunglasses","data/pink_sunglasses"),
      "backpack":("a photo of sks backpack","data/backpack"),"teapot":("a photo of sks teapot","data/teapot"),
      "candle":("a photo of sks candle","data/candle"),"rc_car":("a photo of sks toy car","data/rc_car"),
      "watercolor":("a watercolor of a landscape in sks style","data/style_watercolor"),
      "sketch":("a pencil sketch in sks style","data/style_sketch")}
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    out={}
    for name,(prompt,ddir) in CONC.items():
        if not os.path.isdir(f"{G}/{ddir}"): continue
        refs=M.load_folder(f"{G}/{ddir}"); out[name]={}
        for r in [4,8,16]:
            ck=f"{G}/ckpts/{name}_r{r}.pt"
            if not os.path.exists(ck): ck=f"{G}/ckpts/{name}_indep_r{r}.pt"
            if not os.path.exists(ck): continue
            d=torch.load(ck,map_location="cpu"); ad=P.inject(pipe.unet,d["rank"],mode="vanilla"); P.set_Qs(ad,d["Qs"])
            sm=[pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in range(3)]
            out[name][f"r{r}"]={"clip_i":round(M.clip_i(sm,refs),3),"dino_i":round(M.dino_i(sm,refs) or 0,3)}
            print(f"  {name} r{r}: {out[name]['r'+str(r)]}",flush=True)
            pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    json.dump(out,open(f"{G}/results/fidelity_all_ranks.json","w"),indent=2); print("FIDELITY_ALL_DONE")
if __name__=="__main__": main()
