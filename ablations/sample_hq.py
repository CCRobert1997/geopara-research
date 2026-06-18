#!/usr/bin/env python3
"""HQ sampler: DPM++ 2M, 50 steps, negative prompt, optional 768. Big quality lift over DDIM@30.
Usage: sample_hq.py <out_png> [--ckpt a.pt] [--prompts "p1|p2"] [--seed 1] [--steps 50] [--res 512] [--neg "..."]"""
import sys, os, argparse, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(__file__)); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"
NEG="blurry, low quality, distorted, deformed, extra limbs, bad anatomy, jpeg artifacts, watermark, text"

def grid(imgs, cols):
    from PIL import Image
    w,h=imgs[0].size; rows=(len(imgs)+cols-1)//cols
    g=Image.new("RGB",(cols*w,rows*h),(255,255,255))
    for i,im in enumerate(imgs): g.paste(im,((i%cols)*w,(i//cols)*h))
    return g

def build(ckpt=None, merged=None):
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True)
    if ckpt or merged:
        d=torch.load(ckpt or merged, map_location="cuda"); Qs=d["Qs"]; r=d.get("rank", next(iter(Qs.values())).shape[1])
        ad=P.inject(pipe.unet, r, mode="vanilla"); P.set_Qs(ad, Qs)
    return pipe

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--ckpt",default=None)
    ap.add_argument("--prompts",default="a photo of sks dog|sks dog on the beach|sks dog wearing a santa hat|sks dog in a bucket")
    ap.add_argument("--seed",type=int,default=1); ap.add_argument("--steps",type=int,default=50)
    ap.add_argument("--res",type=int,default=512); ap.add_argument("--neg",default=NEG)
    a=ap.parse_args()
    pipe=build(a.ckpt)
    imgs=[pipe(p, negative_prompt=a.neg, num_inference_steps=a.steps, guidance_scale=7.0,
               height=a.res, width=a.res, generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
          for p in a.prompts.split("|")]
    grid(imgs,len(a.prompts.split("|"))).save(a.out); print("saved",a.out)

if __name__=="__main__": main()
