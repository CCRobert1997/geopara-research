#!/usr/bin/env python3
"""HQ 3-concept merge sampler (DPM++2M Karras, 50 steps, neg prompt), parameterized by rank & r'.
Builds GeoMerge and γ-cap merged adapters, samples each concept ALONE -> 2-row labeled grid.
Usage: merge_hq_3concept.py --rank 16 --rp 24"""
import sys, os, argparse, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(__file__)); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"; SAMP="/home/ubuntu/shangyu_comfyui/geopara_research/samples"
NEG="blurry, low quality, distorted, deformed, bad anatomy, jpeg artifacts, watermark, text"
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp):
    Q=torch.linalg.qr(torch.cat(Qs,dim=1)).Q; return Q[:,:min(rp,Q.shape[1])]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--rank",type=int,default=16); ap.add_argument("--rp",type=int,default=24)
    ap.add_argument("--seed",type=int,default=1); a=ap.parse_args()
    names=["dog","sunglasses","backpack"]; CK="/home/ubuntu/shangyu_comfyui/geopara_research/ckpts"
    D={n:torch.load(f"{CK}/{n}_r{a.rank}.pt",map_location="cpu") for n in names}
    Qd={n:D[n]["Qs"] for n in names}; cls=[D[n]["cls"] for n in names]
    layers=[k for k in Qd["dog"] if all(k in Qd[n] for n in names)]
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    prompts=[f"a photo of sks {c}" for c in cls]
    rows={}
    for m,fn in [("geomerge",lambda L:geo_merge([Qd[n][L] for n in names],[1,1,1],a.rp)),
                 ("gammacap",lambda L:gamma_cap([Qd[n][L] for n in names],a.rp))]:
        merged={L:fn(L) for L in layers}
        ad=P.inject(pipe.unet,a.rp,mode="vanilla"); P.set_Qs(ad,merged)
        rows[m]=[pipe(p,negative_prompt=NEG,num_inference_steps=50,guidance_scale=7.0,
                      generator=torch.Generator("cuda").manual_seed(a.seed)).images[0] for p in prompts]
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    from PIL import Image, ImageDraw
    w,h=rows["geomerge"][0].size; g=Image.new("RGB",(w*3,h*2+40),(255,255,255)); d=ImageDraw.Draw(g)
    for r,m in enumerate(["geomerge","gammacap"]):
        for c,im in enumerate(rows[m]): g.paste(im,(c*w,20+r*h))
        d.text((4,20+r*h+2),m,fill=(255,0,0))
    for c,n in enumerate(cls): d.text((c*w+4,4),f"sks {n}",fill=(0,0,0))
    out=f"{SAMP}/p2_3concept_r{a.rank}_rp{a.rp}_HQ.png"; g.save(out); print("saved",out)
if __name__=="__main__": main()
