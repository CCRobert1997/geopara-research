#!/usr/bin/env python3
"""P-2 merge experiment: GeoMerge vs gamma-cap on the SAME trained Q_i (real SD1.5 adapters).
For each merge method and target rank r', build a merged per-layer Q*, sample multi-concept grids,
and measure per-concept captured energy (balance). MEASURED. system=GeoPaRa."""
import sys, os, json, argparse
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
sys.path.insert(0, os.path.dirname(__file__)); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"
SAMP="/home/ubuntu/shangyu_comfyui/geopara_research/samples"
RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"

def geo_merge(Qs, ws, rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1)
    U,S,_=torch.linalg.svd(C,full_matrices=False)          # fast path == top eigvecs of Σ wQQᵀ
    return U[:,:rp]
def gamma_cap(Qs, rp):
    C=torch.cat(Qs,dim=1); Q=torch.linalg.qr(C).Q
    return Q[:,:min(rp,Q.shape[1])]
def captured(Qstar, Qi):
    return (torch.linalg.matrix_norm(Qstar.t()@Qi)**2 / Qi.shape[1]).item()

def grid(imgs, cols):
    from PIL import Image
    w,h=imgs[0].size; rows=(len(imgs)+cols-1)//cols
    g=Image.new("RGB",(cols*w,rows*h),(255,255,255))
    for i,im in enumerate(imgs): g.paste(im,((i%cols)*w,(i//cols)*h))
    return g

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--a",default="../ckpts/dog_r4.pt"); ap.add_argument("--b",default="../ckpts/sunglasses_r4.pt")
    ap.add_argument("--rprimes",default="4,8"); ap.add_argument("--seed",type=int,default=1); ap.add_argument("--steps",type=int,default=30)
    a=ap.parse_args()
    da=torch.load(a.a,map_location="cpu"); db=torch.load(a.b,map_location="cpu")
    QA,QB=da["Qs"],db["Qs"]; layers=[k for k in QA if k in QB]
    print(f"# P-2 merge: {da['cls']} + {db['cls']} | {len(layers)} shared layers | r_i={da['rank']}")
    prompts=[f"a photo of sks {da['cls']}", f"a photo of sks {db['cls']}",
             f"a photo of sks {da['cls']} wearing sks {db['cls']}",
             f"sks {da['cls']} wearing sks {db['cls']} on the beach"]
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
    rows={}
    for method,fn in [("geomerge", lambda L,rp: geo_merge([QA[L],QB[L]],[1.0,1.0],rp)),
                      ("gammacap", lambda L,rp: gamma_cap([QA[L],QB[L]],rp))]:
        for rp in [int(x) for x in a.rprimes.split(",")]:
            merged={L: fn(L,rp) for L in layers}
            # captured energy (balance) averaged over layers
            cap_a=sum(captured(merged[L],QA[L]) for L in layers)/len(layers)
            cap_b=sum(captured(merged[L],QB[L]) for L in layers)/len(layers)
            rows[f"{method}_r{rp}"]={"cap_concept_a":round(cap_a,3),"cap_concept_b":round(cap_b,3),
                                     "balance_min":round(min(cap_a,cap_b),3)}
            print(f"  {method:9s} r'={rp}: captured {da['cls']}={cap_a:.3f}  {db['cls']}={cap_b:.3f}  (min={min(cap_a,cap_b):.3f})")
            # sample
            adapted=P.inject(pipe.unet, rp, mode="vanilla"); P.set_Qs(adapted, merged)
            imgs=[pipe(p,num_inference_steps=a.steps,guidance_scale=7.5,
                       generator=torch.Generator("cuda").manual_seed(a.seed)).images[0] for p in prompts]
            out=f"{SAMP}/p2_{method}_r{rp}.png"; grid(imgs,len(prompts)).save(out)
            print(f"    grid -> {out}")
            # restore base unet for next method (re-inject overwrites, but set_Qs on fresh inject each time is fine
            # because inject replaces modules; need to reload unet to avoid stacking) -> reload
            pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    os.makedirs(RES,exist_ok=True)
    json.dump(rows, open(f"{RES}/p2_merge_metrics.json","w"), indent=2)
    print(f"\nmetrics -> {RES}/p2_merge_metrics.json\nDONE")

if __name__=="__main__": main()
