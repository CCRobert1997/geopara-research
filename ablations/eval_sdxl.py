#!/usr/bin/env python3
"""E1 eval on SDXL: (1) single-concept fidelity sanity, (2) rank-budget merge worst-concept captured +
worst-concept DINO-I, (3) composition all-present. GeoMerge vs γ-cap, SAME Qᵢ. MEASURED. system=GeoPaRa.
Usage: eval_sdxl.py <rank> [mode]   mode in {fidelity,merge,compose,all} default all
"""
import os, sys, json, statistics
os.environ.setdefault("HF_HOME", "/home/ubuntu/shangyu_comfyui/hf_cache")
import torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler, AutoencoderKL
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G = "/home/ubuntu/shangyu_comfyui/geopara_research"; SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
NEG = "blurry, low quality, jpeg artifacts, watermark, text, deformed"; SIZE = 768
CONC = {
 "dog":dict(prompt="a photo of sks dog",ref="data/dog",obj="a dog"),
 "sunglasses":dict(prompt="a photo of sks sunglasses",ref="data/pink_sunglasses",obj="sunglasses"),
 "teapot":dict(prompt="a photo of sks teapot",ref="data/teapot",obj="a teapot"),
 "backpack":dict(prompt="a photo of sks backpack",ref="data/backpack",obj="a backpack"),
 "watercolor":dict(prompt="an artwork in sks style",ref="data/style_watercolor",obj="a watercolor painting",style=True),
 "sketch":dict(prompt="an artwork in sks style",ref="data/style_sketch",obj="a pencil sketch",style=True),
}
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def cap(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()
def ckp(n,R): return f"{G}/ckpts/{n}_sdxl_r{R}.pt"

def main():
    R=int(sys.argv[1]) if len(sys.argv)>1 else 8
    mode=sys.argv[2] if len(sys.argv)>2 else "all"
    have=[n for n in CONC if os.path.exists(ckp(n,R))]
    print(f"# SDXL eval rank {R}, concepts with ckpt: {have}", flush=True)
    vae=AutoencoderKL.from_pretrained(SDXL,subfolder="vae").to("cuda",torch.float16) if False else None
    pipe=StableDiffusionXLPipeline.from_pretrained(SDXL,torch_dtype=torch.float16,variant="fp16",use_safetensors=True).to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    ad=P.inject(pipe.unet,R,mode="vanilla")
    refs={n:M.load_folder(f"{G}/{CONC[n]['ref']}") for n in have}
    Q={n:torch.load(ckp(n,R),map_location="cpu")["Qs"] for n in have}
    def render(merged,prompt,seeds):
        # Qs were trained in fp32; cast to the pipe (fp16) adapter via set_Qs
        P.set_Qs(ad,merged)
        return [pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,
                     height=SIZE,width=SIZE,generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in seeds]
    out={}
    if mode in("fidelity","all"):
        fid={}; tiles=[]
        for n in have:
            ims=render({L:Q[n][L] for L in Q[n]},CONC[n]["prompt"],[1,2,3])
            ci=round(M.clip_i(ims,refs[n]),3); di=round(M.dino_i(ims,refs[n]) or 0,3)
            fid[n]={"clip_i":ci,"dino_i":di}; tiles.append((n,ims[0]))
            print(f"  [fidelity] {n}: CLIP-I={ci} DINO-I={di}",flush=True)
        out["fidelity"]=fid
        if tiles:
            w=256; g=Image.new("RGB",(w*len(tiles),w+16),(255,255,255)); d=ImageDraw.Draw(g)
            for i,(n,im) in enumerate(tiles): g.paste(im.resize((w,w)),(i*w,16)); d.text((i*w+3,2),n,fill=(0,0,0))
            g.save(f"{G}/samples/sdxl_fidelity_r{R}.png")
    if mode in("merge","all"):
        objs=[n for n in have if not CONC[n].get("style")]
        mr=[]
        for k in [2,3,4]:
            if k>len(objs): break
            sub=objs[:k]; layers=[L for L in Q[sub[0]] if all(L in Q[n] for n in sub)]; rp=max(R,k*R//2)
            gm={L:geo_merge([Q[n][L] for n in sub],[1]*k,rp) for L in layers}
            gc={L:gamma_cap([Q[n][L] for n in sub],rp) for L in layers}
            capg=min(sum(cap(gm[L],Q[n][L]) for L in layers)/len(layers) for n in sub)
            capc=min(sum(cap(gc[L],Q[n][L]) for L in layers)/len(layers) for n in sub)
            dgm={};dgc={}
            for n in sub:
                gi=render(gm,CONC[n]["prompt"],[1,2,3,4]); ci=render(gc,CONC[n]["prompt"],[1,2,3,4])
                dgm[n]=round(M.dino_i(gi,refs[n]) or 0,3); dgc[n]=round(M.dino_i(ci,refs[n]) or 0,3)
            wg=min(dgm.values()); wc=min(dgc.values())
            row={"k":k,"rprime":rp,"geo_worst_captured":round(capg,3),"gcap_worst_captured":round(capc,3),
                 "geo_worst_dino":wg,"gcap_worst_dino":wc,"delta_worst_dino":round(wg-wc,3),
                 "delta_worst_captured":round(capg-capc,3)}
            mr.append(row); print(f"  [merge] k={k} rp={rp}: capturedΔ={row['delta_worst_captured']:+.3f}  worstDINOΔ={row['delta_worst_dino']:+.3f}",flush=True)
        out["merge"]=mr
    if mode in("compose","all"):
        TASKS=[(["dog","sunglasses"],"a photo of sks dog wearing sks sunglasses"),
               (["dog","sunglasses","teapot"],"a photo of sks dog, sks sunglasses, sks teapot, all clearly in frame"),
               (["dog","watercolor"],"a sks dog in sks watercolor style")]
        cr=[]
        for names,prompt in TASKS:
            if not all(n in Q for n in names): continue
            k=len(names); layers=[L for L in Q[names[0]] if all(L in Q[n] for n in names)]; rp=4
            for meth,fn in [("geo",lambda Qs:geo_merge(Qs,[1]*k,rp)),("gcap",lambda Qs:gamma_cap(Qs,rp))]:
                ims=render({L:fn([Q[n][L] for n in names]) for L in layers},prompt,list(range(1,9)))
                ap=sum(1 for im in ims if all(M.presence(im,CONC[n]["obj"])>0.5 for n in names))/len(ims)
                cr.append({"concepts":names,"method":meth,"rprime":rp,"all_present":round(ap,3)})
                print(f"  [compose] {'+'.join(names)} {meth}: all-present={ap:.3f}",flush=True)
            w=200; row=cr[-2:];
        out["compose"]=cr
    json.dump(out,open(f"{G}/results/e1_sdxl_r{R}.json","w"),indent=2)
    print("SDXL_EVAL_DONE")

if __name__=="__main__":
    main()
