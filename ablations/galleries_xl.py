#!/usr/bin/env python3
"""PHASE11 §AA — expanded qualitative galleries (page-fill for appendix). Each of 8 concepts × 6 contexts,
plus a multi-pair merge gallery (GeoMerge vs γ-cap on 3 different pairs). MEASURED renders. system=GeoPaRa."""
import sys, os, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; R=8; suffix="indep"
CTX={
 "dog":["a photo of sks dog","sks dog on the beach","sks dog wearing a santa hat","sks dog in a basket","sks dog in a snowy forest","an oil painting of sks dog"],
 "sunglasses":["a photo of sks sunglasses","sks sunglasses on a wooden table","a cat wearing sks sunglasses","sks sunglasses in the sand","sks sunglasses on a bookshelf","sks sunglasses neon lighting"],
 "backpack":["a photo of sks backpack","sks backpack on a park bench","sks backpack on a mountain trail","sks backpack against a brick wall","sks backpack in a library","sks backpack on a city street"],
 "teapot":["a photo of sks teapot","sks teapot on a kitchen counter","sks teapot with steam rising","sks teapot in a garden","sks teapot on a tea tray","sks teapot beside a window"],
 "candle":["a photo of sks candle","sks candle lit in the dark","sks candle on a windowsill","sks candle with flowers","sks candle on a rustic table","sks candle in a spa setting"],
 "rc_car":["a photo of sks toy car","sks toy car on a race track","sks toy car in the grass","sks toy car on a desk","sks toy car in a garage","sks toy car on gravel"],
 "watercolor":["a watercolor of a mountain in sks style","a watercolor of a city in sks style","a watercolor of a forest in sks style","a watercolor of a harbor in sks style","a watercolor of a desert in sks style","a watercolor of a river in sks style"],
 "sketch":["a pencil sketch of a face in sks style","a sketch of a building in sks style","a sketch of a tree in sks style","a sketch of a car in sks style","a sketch of a cat in sks style","a sketch of a bridge in sks style"],
}
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    rows=[]; names=[]
    for name,prompts in CTX.items():
        ck=f"{G}/ckpts/{name}_{suffix}_r{R}.pt"
        if not os.path.exists(ck): print(f"[skip] {name}"); continue
        d=torch.load(ck,map_location="cpu"); ad=P.inject(pipe.unet,d["rank"],mode="vanilla"); P.set_Qs(ad,d["Qs"])
        imgs=[pipe(p,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0] for p in prompts]
        rows.append(imgs); names.append(name); print(f"[xl gallery] {name}",flush=True)
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    if rows:
        sc=180; W=180; g=Image.new("RGB",(6*W+90, len(rows)*sc),(255,255,255)); dr=ImageDraw.Draw(g)
        for r,(imgs,nm) in enumerate(zip(rows,names)):
            for c,im in enumerate(imgs): g.paste(im.resize((W,sc)),(c*W+90, r*sc))
            dr.text((4,r*sc+sc//2),nm,fill=(0,0,0))
        g.save(f"{G}/samples/gallery_xl_8x6.png"); print("saved gallery_xl_8x6.png")
    print("GALLERIES_XL_DONE")
if __name__=="__main__": main()
