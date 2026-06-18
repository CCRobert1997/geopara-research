#!/usr/bin/env python3
"""PHASE5 §P — style⊕content GeoMerge. Merge a style adapter (watercolor/sketch) with an object adapter
(dog/teapot) and render styled-object prompts. Tests whether the optimal merge composes orthogonal
*kinds* of concepts. MEASURED: CLIP-I to object refs + CLIP-T to styled prompt + qualitative grid. system=GeoPaRa."""
import sys, os, json, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; R=8; rp=12; suffix="indep"
# (object, style, styled prompt, object refs)
COMBOS=[("dog","watercolor","a watercolor painting of sks dog in sks style","data/dog"),
        ("teapot","sketch","a pencil sketch of sks teapot in sks style","data/teapot")]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    out={}; tiles=[]
    for obj,sty,prompt,oref in COMBOS:
        po=f"{G}/ckpts/{obj}_{suffix}_r{R}.pt"; ps=f"{G}/ckpts/{sty}_{suffix}_r{R}.pt"
        if not (os.path.exists(po) and os.path.exists(ps)): print(f"[skip] {obj}+{sty}"); continue
        Do=torch.load(po,map_location="cpu")["Qs"]; Ds=torch.load(ps,map_location="cpu")["Qs"]
        layers=[L for L in Do if L in Ds]; refs=M.load_folder(f"{G}/{oref}")
        for method,fn in [("geo",lambda Qs:geo_merge(Qs,[1,1],rp)),("gcap",lambda Qs:gamma_cap(Qs,rp))]:
            merged={L:fn([Do[L],Ds[L]]) for L in layers}
            ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged)
            im=pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0]
            ci=round(M.clip_i([im],refs),3); ct=round(M.clip_t([im],prompt),3)
            out[f"{obj}+{sty}/{method}"]={"clip_i_obj":ci,"clip_t":ct}
            tiles.append((f"{method}:{obj}+{sty} I={ci} T={ct}",im))
            print(f"  {obj}+{sty} {method}: CLIP-I(obj)={ci} CLIP-T={ct}",flush=True)
            pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    if tiles:
        sc=220; g=Image.new("RGB",(len(tiles)*sc, sc+18),(255,255,255)); d=ImageDraw.Draw(g)
        for i,(lab,im) in enumerate(tiles): g.paste(im.resize((sc,sc)),(i*sc,18)); d.text((i*sc+2,2),lab,fill=(0,0,0))
        g.save(f"{G}/samples/style_content_merge.png")
    json.dump(out,open(f"{G}/results/style_content_merge.json","w"),indent=2); print("STYLE_CONTENT_DONE")
if __name__=="__main__": main()
