#!/usr/bin/env python3
"""Sample SD1.5 with optional PaRa adapter (from a ckpt of per-layer Qs, or a merged Q dict).
Usage: sample_para.py <out_png> [--ckpt a.pt] [--prompts "p1|p2|..."] [--seed 0] [--steps 30]"""
import sys, os, argparse
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
sys.path.insert(0, os.path.dirname(__file__)); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"

def grid(imgs, cols):
    from PIL import Image
    w,h=imgs[0].size; rows=(len(imgs)+cols-1)//cols
    g=Image.new("RGB",(cols*w,rows*h),(255,255,255))
    for i,im in enumerate(imgs): g.paste(im,((i%cols)*w,(i//cols)*h))
    return g

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("out")
    ap.add_argument("--ckpt",default=None); ap.add_argument("--merged",default=None)
    ap.add_argument("--prompts",default="a photo of sks dog|a photo of sks dog on the beach|a photo of sks dog wearing a hat|sks dog in a bucket")
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--steps",type=int,default=30)
    a=ap.parse_args()
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
    if a.ckpt or a.merged:
        d=torch.load(a.ckpt or a.merged,map_location="cuda")
        Qs=d["Qs"]; r=d.get("rank", next(iter(Qs.values())).shape[1])
        adapted=P.inject(pipe.unet, r, mode="vanilla"); P.set_Qs(adapted, Qs)
        print(f"loaded adapter ({len(Qs)} layers, rank {r})")
    prompts=a.prompts.split("|"); imgs=[]
    for p in prompts:
        g=torch.Generator("cuda").manual_seed(a.seed)
        imgs.append(pipe(p,num_inference_steps=a.steps,guidance_scale=7.5,generator=g).images[0])
    grid(imgs,len(prompts)).save(a.out); print("saved",a.out)

if __name__=="__main__": main()
