#!/usr/bin/env python3
"""P-2 decisive: 3-concept merge (dog+sunglasses+backpack), each rank 4 (Σ=12) -> r'=8.
gamma-cap (concat+QR+truncate, backpack last) should STARVE the last concept; GeoMerge (order-
invariant top-r' eigenproj) should retain all three. Sample each concept ALONE from each merged
adapter -> a 2-row grid (the AAAI money figure). MEASURED. system=GeoPaRa."""
import sys, os, json
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
sys.path.insert(0, os.path.dirname(__file__)); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"
SAMP="/home/ubuntu/shangyu_comfyui/geopara_research/samples"; RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"

def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp):
    Q=torch.linalg.qr(torch.cat(Qs,dim=1)).Q; return Q[:,:min(rp,Q.shape[1])]
def captured(Qs_,Qi): return (torch.linalg.matrix_norm(Qs_.t()@Qi)**2/Qi.shape[1]).item()

def main():
    rp=8
    cks=[("dog","../ckpts/dog_r4.pt"),("sunglasses","../ckpts/sunglasses_r4.pt"),("backpack","../ckpts/backpack_r4.pt")]
    Ds=[torch.load(p,map_location="cpu") for _,p in cks]; cls=[d["cls"] for d in Ds]
    layers=[k for k in Ds[0]["Qs"] if all(k in d["Qs"] for d in Ds)]
    print(f"# P-2 decisive 3-concept merge: {cls} | {len(layers)} layers | r_i=4, Σ=12, r'={rp}")
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
    prompts=[f"a photo of sks {c}" for c in cls]
    methods={"geomerge": lambda L: geo_merge([Ds[0]["Qs"][L],Ds[1]["Qs"][L],Ds[2]["Qs"][L]],[1,1,1],rp),
             "gammacap": lambda L: gamma_cap([Ds[0]["Qs"][L],Ds[1]["Qs"][L],Ds[2]["Qs"][L]],rp)}  # backpack last
    rows_imgs={}; metrics={}
    for m,fn in methods.items():
        merged={L:fn(L) for L in layers}
        caps=[sum(captured(merged[L],Ds[i]["Qs"][L]) for L in layers)/len(layers) for i in range(3)]
        metrics[m]={cls[i]:round(caps[i],3) for i in range(3)}
        print(f"  {m:9s}: " + "  ".join(f"{cls[i]}={caps[i]:.3f}" for i in range(3)) + f"  (min={min(caps):.3f})")
        adapted=P.inject(pipe.unet, rp, mode="vanilla"); P.set_Qs(adapted, merged)
        rows_imgs[m]=[pipe(p,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator("cuda").manual_seed(1)).images[0] for p in prompts]
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    # 2-row grid: rows=methods, cols=concepts
    from PIL import Image, ImageDraw
    w,h=rows_imgs["geomerge"][0].size; W=w*3; H=h*2+40
    g=Image.new("RGB",(W,H),(255,255,255)); d=ImageDraw.Draw(g)
    for r,m in enumerate(["geomerge","gammacap"]):
        for c,im in enumerate(rows_imgs[m]): g.paste(im,(c*w, 20+r*(h)))
        d.text((4, 20+r*h+2), m, fill=(255,0,0))
    for c,name in enumerate(cls): d.text((c*w+4,4), f"sks {name}", fill=(0,0,0))
    out=f"{SAMP}/p2_3concept_decisive.png"; g.save(out); print(f"grid -> {out}")
    json.dump(metrics, open(f"{RES}/p2_3concept_metrics.json","w"), indent=2)
    print(f"metrics -> {RES}/p2_3concept_metrics.json\nDONE")

if __name__=="__main__": main()
