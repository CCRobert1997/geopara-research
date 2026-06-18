#!/usr/bin/env python3
"""Per-concept CLIP-I fidelity for a ckpt set (vanilla single-concept OR ortho-trained), to check
criterion (i): ortho per-concept fidelity >= vanilla - 0.03. Usage: eval_ortho.py <tag>
 tag="" -> vanilla ({concept}_r8.pt); tag="ortho_lam1.0" -> ortho_lam1.0_{concept}_r8.pt"""
import sys, os, glob, json, torch
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from transformers import CLIPModel, CLIPProcessor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"; CLIP=f"{G}/models/clip-b32"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
CONC=[("dog","a photo of sks dog","data/dog"),("sunglasses","a photo of sks sunglasses","data/pink_sunglasses"),
      ("backpack","a photo of sks backpack","data/backpack"),("watercolor","an artwork in sks style","data/style_watercolor")]
clip=CLIPModel.from_pretrained(CLIP).to("cuda").eval(); cp=CLIPProcessor.from_pretrained(CLIP)
@torch.no_grad()
def emb(imgs): px=cp(images=imgs,return_tensors="pt").to("cuda"); f=clip.get_image_features(**px); return f/f.norm(dim=-1,keepdim=True)
def ref(folder):
    fs=sorted(glob.glob(f"{G}/{folder}/*.jpg")+glob.glob(f"{G}/{folder}/*.png")); return emb([Image.open(f).convert("RGB") for f in fs]).mean(0,keepdim=True)
def main():
    tag=sys.argv[1] if len(sys.argv)>1 else ""
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    res={}
    for name,prompt,reffolder in CONC:
        ck=f"{G}/ckpts/{(tag+'_') if tag else ''}{name}_r8.pt"
        if not os.path.exists(ck): print(f"  [missing] {ck}"); continue
        d=torch.load(ck,map_location="cpu"); Qs=d["Qs"]; r=d["rank"]
        ad=P.inject(pipe.unet,r,mode="vanilla"); P.set_Qs(ad,Qs)
        imgs=[pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,
                   generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in (1,2,3)]
        sim=(emb(imgs)@ref(reffolder).t()).mean().item(); res[name]=round(sim,3)
        print(f"  {name:12s} CLIP-I={sim:.3f}",flush=True)
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    res["_min"]=round(min(v for k,v in res.items() if not k.startswith("_")),3)
    res["_mean"]=round(sum(v for k,v in res.items() if not k.startswith("_"))/len([k for k in res if not k.startswith("_")]),3)
    json.dump(res, open(f"{G}/results/fidelity_{tag or 'vanilla'}.json","w"), indent=2)
    print(f"  => min={res['_min']} mean={res['_mean']}  (tag={tag or 'vanilla'})")
if __name__=="__main__": main()
