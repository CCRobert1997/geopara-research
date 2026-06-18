#!/usr/bin/env python3
"""PHASE4 §L — qualitative merge gallery: GeoMerge vs γ-cap on a 2-concept merge under a rank budget.
Renders each concept's prompt under both merges -> shows γ-cap dropping a concept while GeoMerge keeps both.
MEASURED renders + per-image CLIP-I. system=GeoPaRa."""
import sys, os, json, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
PAIRS=[("dog","sunglasses","a photo of sks dog","a photo of sks sunglasses","data/dog","data/pink_sunglasses")]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def main():
    R=8; rp=8; suffix="indep"
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    res={}; tiles=[]
    for a,b,pa,pb,da,db in PAIRS:
        da_=torch.load(f"{G}/ckpts/{a}_{suffix}_r{R}.pt",map_location="cpu"); db_=torch.load(f"{G}/ckpts/{b}_{suffix}_r{R}.pt",map_location="cpu")
        layers=[L for L in da_["Qs"] if L in db_["Qs"]]
        refa=M.load_folder(f"{G}/{da}"); refb=M.load_folder(f"{G}/{db}")
        for method,fn in [("geo",geo_merge),("gcap",lambda Qs,ws,rp: gamma_cap(Qs,rp))]:
            merged={L:fn([da_["Qs"][L],db_["Qs"][L]],[1,1],rp) for L in layers}
            ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged)
            ia=pipe(pa,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0]
            ib=pipe(pb,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0]
            ca=round(M.clip_i([ia],refa),3); cb=round(M.clip_i([ib],refb),3)
            res[f"{a}+{b}/{method}"]={f"clip_i_{a}":ca,f"clip_i_{b}":cb}
            tiles.append((f"{method}:{a}={ca}",ia)); tiles.append((f"{method}:{b}={cb}",ib))
            print(f"  {method}: CLIP-I({a})={ca} CLIP-I({b})={cb}",flush=True)
            pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    sc=220; W=sc; g=Image.new("RGB",(len(tiles)*W, sc+18),(255,255,255)); d=ImageDraw.Draw(g)
    for i,(lab,im) in enumerate(tiles): g.paste(im.resize((W,sc)),(i*W,18)); d.text((i*W+2,2),lab,fill=(0,0,0))
    g.save(f"{G}/samples/merge_gallery_geo_vs_gcap.png")
    json.dump(res,open(f"{G}/results/merge_gallery.json","w"),indent=2)
    print("MERGE_GALLERY_DONE")
if __name__=="__main__": main()
