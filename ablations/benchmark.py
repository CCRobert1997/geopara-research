#!/usr/bin/env python3
"""APPENDIX benchmark workhorse. For the independent-init concept set:
 (1) single-concept fidelity (CLIP-I, DINO-I, CLIP-T) per concept;
 (2) k-concept merge GeoMerge vs γ-cap across rank budgets: per-concept + min/mean metrics + grids.
Usage: benchmark.py --ranks 8 --budgets 16,24,32 --k 4,6,8 --suffix indep
MEASURED. system=GeoPaRa."""
import sys, os, json, argparse, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
# name, prompt, ref-folder, object-word (for presence)
CONC=[("dog","a photo of sks dog","data/dog","a dog"),
      ("sunglasses","a photo of sks sunglasses","data/pink_sunglasses","sunglasses"),
      ("backpack","a photo of sks backpack","data/backpack","a backpack"),
      ("watercolor","an artwork in sks style","data/style_watercolor","a watercolor painting"),
      ("sketch","an artwork in sks style","data/style_sketch","a pencil sketch"),
      ("teapot","a photo of sks teapot","data/teapot","a teapot"),
      ("candle","a photo of sks candle","data/candle","a candle"),
      ("rc_car","a photo of sks toy car","data/rc_car","a toy car")]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def grid(imgs,cols,labels=None):
    w,h=imgs[0].size; r=(len(imgs)+cols-1)//cols; g=Image.new("RGB",(cols*w,r*h+(18 if labels else 0)),(255,255,255)); d=ImageDraw.Draw(g)
    for i,im in enumerate(imgs): g.paste(im,((i%cols)*w,(i//cols)*h+(18 if labels else 0)))
    if labels:
        for i,l in enumerate(labels[:cols]): d.text((i*w+3,3),l,fill=(0,0,0))
    return g

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ranks",default="8"); ap.add_argument("--budgets",default="16,24,32")
    ap.add_argument("--k",default="4,6,8"); ap.add_argument("--suffix",default="indep"); ap.add_argument("--seed",type=int,default=1)
    a=ap.parse_args()
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    def ck(name,R): return f"{G}/ckpts/{name}_{a.suffix}_r{R}.pt" if a.suffix else f"{G}/ckpts/{name}_r{R}.pt"
    avail=[c for c in CONC if os.path.exists(ck(c[0],int(a.ranks.split(',')[0])))]
    refs={c[0]:M.load_folder(f"{G}/{c[2]}") for c in avail}
    out={"single":{}, "merge":[]}

    # (1) single-concept fidelity
    for R in [int(x) for x in a.ranks.split(",")]:
        for name,prompt,_,_ in avail:
            d=torch.load(ck(name,R),map_location="cpu"); ad=P.inject(pipe.unet,d["rank"],mode="vanilla"); P.set_Qs(ad,d["Qs"])
            imgs=[pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in (1,2,3)]
            out["single"][f"{name}_r{R}"]={"clip_i":round(M.clip_i(imgs,refs[name]),3),
                "dino_i":(round(M.dino_i(imgs,refs[name]),3) if M.dino_i(imgs,refs[name]) is not None else None),
                "clip_t":round(M.clip_t(imgs,prompt.replace("sks ","")),3)}
            print(f"[single] {name} r{R}: {out['single'][f'{name}_r{R}']}",flush=True)
            pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")

    # (2) merge GeoMerge vs γ-cap
    for R in [int(x) for x in a.ranks.split(",")]:
        for k in [int(x) for x in a.k.split(",")]:
            sub=avail[:k]; names=[c[0] for c in sub]; Sig=k*R
            Q={n:torch.load(ck(n,R),map_location="cpu")["Qs"] for n in names}
            layers=[L for L in Q[names[0]] if all(L in Q[n] for n in names)]
            for rp in [int(x) for x in a.budgets.split(",")]:
                if rp>Sig: continue
                row={"rank":R,"k":k,"rprime":rp,"Sigma":Sig}
                for method,fn in [("geomerge",lambda L:geo_merge([Q[n][L] for n in names],[1]*k,rp)),
                                  ("gammacap",lambda L:gamma_cap([Q[n][L] for n in names],rp))]:
                    merged={L:fn(L) for L in layers}; ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged)
                    imgs=[pipe(c[1],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(a.seed)).images[0] for c in sub]
                    ci={sub[i][0]:M.clip_i([imgs[i]],refs[sub[i][0]]) for i in range(k)}
                    di={sub[i][0]:(M.dino_i([imgs[i]],refs[sub[i][0]]) or 0) for i in range(k)}
                    row[method]={"clip_i_min":round(min(ci.values()),3),"clip_i_mean":round(sum(ci.values())/k,3),
                                 "dino_i_min":round(min(di.values()),3),"dino_i_mean":round(sum(di.values())/k,3)}
                    grid(imgs,min(k,8),names).save(f"{G}/samples/bench_{method}_k{k}_r{R}_rp{rp}.png")
                    pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
                row["delta_clip_i_min"]=round(row["geomerge"]["clip_i_min"]-row["gammacap"]["clip_i_min"],3)
                row["delta_dino_i_min"]=round(row["geomerge"]["dino_i_min"]-row["gammacap"]["dino_i_min"],3)
                out["merge"].append(row)
                print(f"[merge] k{k} r{R} rp{rp}: ΔCLIP-I_min={row['delta_clip_i_min']:+.3f} ΔDINO-I_min={row['delta_dino_i_min']:+.3f}",flush=True)
    json.dump(out,open(f"{G}/results/benchmark_{a.suffix}.json","w"),indent=2)
    print(f"\nbenchmark -> {G}/results/benchmark_{a.suffix}.json\nBENCH_DONE")
if __name__=="__main__": main()
