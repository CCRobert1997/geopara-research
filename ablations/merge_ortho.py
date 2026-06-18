#!/usr/bin/env python3
"""Criterion (ii) — merge ORTHO-trained concepts under a rank BUDGET (r' < Σrᵢ): GeoMerge vs γ-cap.
With orthogonal Qᵢ + compression, γ-cap (concat+QR, by order) should starve later concepts; GeoMerge
(top-r' energy, order-invariant) should balance. Per-concept CLIP-I + 2-row grid.
Usage: merge_ortho.py <lam> <rprime>   e.g. merge_ortho.py 1.0 16"""
import sys, os, glob, json, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from transformers import CLIPModel, CLIPProcessor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"; CLIP=f"{G}/models/clip-b32"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
CONC=[("dog","a photo of sks dog","data/dog"),("sunglasses","a photo of sks sunglasses","data/pink_sunglasses"),
      ("backpack","a photo of sks backpack","data/backpack"),("watercolor","an artwork in sks style","data/style_watercolor")]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
clip=CLIPModel.from_pretrained(CLIP).to("cuda").eval(); cp=CLIPProcessor.from_pretrained(CLIP)
@torch.no_grad()
def emb(imgs): px=cp(images=imgs,return_tensors="pt").to("cuda"); f=clip.get_image_features(**px); return f/f.norm(dim=-1,keepdim=True)
def ref(folder):
    fs=sorted(glob.glob(f"{G}/{folder}/*.jpg")+glob.glob(f"{G}/{folder}/*.png")); return emb([Image.open(f).convert("RGB") for f in fs]).mean(0,keepdim=True)
def main():
    lam=sys.argv[1]; rp=int(sys.argv[2])
    names=[c[0] for c in CONC]
    Q={n:torch.load(f"{G}/ckpts/ortho_lam{lam}_{n}_r8.pt",map_location="cpu")["Qs"] for n in names}
    layers=[k for k in Q[names[0]] if all(k in Q[n] for n in names)]
    refs={c[0]:ref(c[2]) for c in CONC}; prompts={c[0]:c[1] for c in CONC}
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    print(f"# merge ortho λ={lam}, {len(names)} concepts r=8 (Σ={8*len(names)}) -> budget r'={rp}")
    rows={}; sims={}
    for method,fn in [("geomerge",lambda L:geo_merge([Q[n][L] for n in names],[1]*len(names),rp)),
                      ("gammacap",lambda L:gamma_cap([Q[n][L] for n in names],rp))]:
        merged={L:fn(L) for L in layers}
        ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged)
        imgs=[pipe(prompts[n],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,
                   generator=torch.Generator("cuda").manual_seed(1)).images[0] for n in names]
        rows[method]=imgs
        sims[method]={n:round((emb([imgs[i]])@refs[n].t()).item(),3) for i,n in enumerate(names)}
        mn=min(sims[method].values())
        print(f"  {method:9s}: "+"  ".join(f"{n}={sims[method][n]:.3f}" for n in names)+f"  (min={mn:.3f})",flush=True)
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    w,h=rows["geomerge"][0].size; g=Image.new("RGB",(w*len(names),h*2+40),(255,255,255)); d=ImageDraw.Draw(g)
    for r,m in enumerate(["geomerge","gammacap"]):
        for c,im in enumerate(rows[m]): g.paste(im,(c*w,20+r*h))
        d.text((4,20+r*h+2),m,fill=(255,0,0))
    for c,n in enumerate(names): d.text((c*w+4,4),n,fill=(0,0,0))
    out=f"{G}/samples/r3_merge_lam{lam}_rp{rp}.png"; g.save(out)
    dmin=min(sims["geomerge"].values())-min(sims["gammacap"].values())
    print(f"  Δmin-CLIP-I (GeoMerge - γcap) = {dmin:+.3f}   (GO bar +0.05)   grid -> {out}")
    json.dump({"lam":lam,"rprime":rp,"sims":sims,"delta_min":round(dmin,3)}, open(f"{G}/results/r3_merge_lam{lam}_rp{rp}.json","w"),indent=2)
    print("DONE")
if __name__=="__main__": main()
