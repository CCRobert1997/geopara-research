#!/usr/bin/env python3
"""PHASE6 §V — 4-concept qualitative merge grid. Render dog/sunglasses/backpack/teapot under a k=4 merge
(budget r'=16) for GeoMerge vs γ-cap, as a 2-row × 4-col grid. Visualizes balanced retention (GeoMerge)
vs concept starvation (γ-cap). MEASURED renders + per-image CLIP-I. system=GeoPaRa."""
import sys, os, json, torch
from PIL import Image, ImageDraw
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
    refs={n:M.load_folder(f"{G}/{DDIR[n]}") for n in NAMES}
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    out={}; rows=[]
    for method,fn in [("geo",lambda Qs:geo_merge(Qs,[1]*4,rp)),("gcap",lambda Qs:gamma_cap(Qs,rp))]:
        merged={L:fn([D[n][L] for n in NAMES]) for L in layers}
        ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged); imgs=[]
        for n in NAMES:
            im=pipe(PROMPT[n],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0]
            ci=round(M.clip_i([im],refs[n]),3); out[f"{method}/{n}"]=ci; imgs.append((f"{n}={ci}",im))
            print(f"  {method} {n}: CLIP-I={ci}",flush=True)
        rows.append((method,imgs)); pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    sc=200; g=Image.new("RGB",(4*sc+50, 2*(sc+16)),(255,255,255)); d=ImageDraw.Draw(g)
    for r,(meth,imgs) in enumerate(rows):
        d.text((2,r*(sc+16)+sc//2),meth,fill=(0,0,0))
        for c,(lab,im) in enumerate(imgs): g.paste(im.resize((sc,sc)),(50+c*sc,r*(sc+16)+16)); d.text((52+c*sc,r*(sc+16)+2),lab,fill=(0,0,0))
    g.save(f"{G}/samples/merge_gallery_k4.png")
    mn_geo=min(out[f"geo/{n}"] for n in NAMES); mn_gc=min(out[f"gcap/{n}"] for n in NAMES)
    out["min_geo"]=mn_geo; out["min_gcap"]=mn_gc
    print(f"  worst-concept CLIP-I: GeoMerge {mn_geo} vs γ-cap {mn_gc}  (Δ {round(mn_geo-mn_gc,3)})")
    json.dump(out,open(f"{G}/results/merge_gallery_k4.json","w"),indent=2); print("MERGE_GALLERY_K4_DONE")
if __name__=="__main__": main()
