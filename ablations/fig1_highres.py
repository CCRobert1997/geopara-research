#!/usr/bin/env python3
"""Fig-1 candidate at full resolution: dog+sunglasses+teapot, k=3, r'=4, GeoMerge vs γ-cap vs naive.
Faithful to the R4b winning config (same Qᵢ, same prompt, 512 native) — just saves FULL-res individual
panels (not a 200px strip) + a clean large grid, and flags which seeds are all-present for easy picking.
MEASURED. system=GeoPaRa."""
import sys, os, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
NAMES=["dog","sunglasses","teapot"]; RP=4; R=8; SUFFIX="indep"; SEEDS=list(range(1,13))
PROMPT="a photo of sks dog, sks sunglasses, sks teapot, all clearly in frame"
OBJ={"dog":"a dog","sunglasses":"sunglasses","teapot":"a teapot"}
OUT=f"{G}/samples/fig1"; os.makedirs(OUT, exist_ok=True)
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def naive_full(Qs): return torch.cat(Qs,dim=1)
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    ad=P.inject(pipe.unet,R,mode="vanilla")
    Q={n:torch.load(f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt",map_location="cpu")["Qs"] for n in NAMES}
    layers=[L for L in Q[NAMES[0]] if all(L in Q[n] for n in NAMES)]
    methods={"GeoMerge":lambda L:geo_merge([Q[n][L] for n in NAMES],[1]*3,RP),
             "gamma-cap":lambda L:gamma_cap([Q[n][L] for n in NAMES],RP),
             "naive-full":lambda L:naive_full([Q[n][L] for n in NAMES])}
    rows={}; allpres={}
    for mname,fn in methods.items():
        P.set_Qs(ad,{L:fn(L) for L in layers}); ims=[]; flags=[]
        for s in SEEDS:
            im=pipe(PROMPT,negative_prompt=NEG,num_inference_steps=50,guidance_scale=7.5,height=512,width=512,
                    generator=torch.Generator("cuda").manual_seed(s)).images[0]
            ims.append(im); ap=all(M.presence(im,OBJ[n])>0.5 for n in NAMES); flags.append(ap)
            im.save(f"{OUT}/{mname}_seed{s:02d}{'_ALL' if ap else ''}.png")   # full 512 res, _ALL tag = all 3 present
        rows[mname]=ims; allpres[mname]=[SEEDS[i] for i,f in enumerate(flags) if f]
        print(f"{mname:11s} all-present rate={sum(flags)/len(flags):.2f}  all-present seeds={allpres[mname]}",flush=True)
    # clean large grid: rows=methods, cols=seeds, tiles 360px, green border if all-present
    tile=360; lab=140; pad=30
    grid=Image.new("RGB",(lab+len(SEEDS)*tile, pad+len(rows)*tile),(255,255,255)); dr=ImageDraw.Draw(grid)
    dr.text((6,8),f"k=3  r'={RP}  |  {PROMPT}",fill=(0,0,0))
    for r,(mname,ims) in enumerate(rows.items()):
        y=pad+r*tile; dr.text((6,y+tile//2),mname,fill=(0,0,0))
        for c,im in enumerate(ims):
            x=lab+c*tile; t=im.resize((tile,tile)); grid.paste(t,(x,y))
            if SEEDS[c] in allpres[mname]:
                dr.rectangle([x,y,x+tile-1,y+tile-1],outline=(20,160,20),width=4)   # green = all 3 present
            dr.text((x+4,y+4),f"s{SEEDS[c]}",fill=(255,255,0))
    grid.save(f"{G}/samples/fig1_dog_sun_teapot_r4_highres.png")
    print(f"\nGrid -> samples/fig1_dog_sun_teapot_r4_highres.png ; full-res panels -> samples/fig1/")
    print("FIG1_DONE")
if __name__=="__main__": main()
