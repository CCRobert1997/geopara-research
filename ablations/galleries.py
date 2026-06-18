#!/usr/bin/env python3
"""APPENDIX galleries — single-concept qualitative grids (each concept × varied contexts).
Big figures for the supplementary. MEASURED renders. system=GeoPaRa."""
import sys, os, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
# concept -> (subject token phrase, [context prompts])
CONC={
 "dog":("sks dog",["a photo of sks dog","sks dog on the beach","sks dog wearing a santa hat","sks dog in a basket"]),
 "sunglasses":("sks sunglasses",["a photo of sks sunglasses","sks sunglasses on a wooden table","a cat wearing sks sunglasses","sks sunglasses in the sand"]),
 "backpack":("sks backpack",["a photo of sks backpack","sks backpack on a park bench","sks backpack on a mountain trail","sks backpack against a brick wall"]),
 "teapot":("sks teapot",["a photo of sks teapot","sks teapot on a kitchen counter","sks teapot with steam rising","sks teapot in a garden"]),
 "candle":("sks candle",["a photo of sks candle","sks candle lit in the dark","sks candle on a windowsill","sks candle with flowers"]),
 "rc_car":("sks toy car",["a photo of sks toy car","sks toy car on a race track","sks toy car in the grass","sks toy car on a desk"]),
 "watercolor":("sks style",["a watercolor of a mountain in sks style","a watercolor of a city in sks style","a watercolor of a forest in sks style","a watercolor of a harbor in sks style"]),
 "sketch":("sks style",["a pencil sketch of a face in sks style","a sketch of a building in sks style","a sketch of a tree in sks style","a sketch of a car in sks style"]),
}
def main():
    suffix="indep"; R=8
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    rows=[]; names=[]
    for name,(tok,prompts) in CONC.items():
        ck=f"{G}/ckpts/{name}_{suffix}_r{R}.pt"
        if not os.path.exists(ck): print(f"[skip] {name}"); continue
        d=torch.load(ck,map_location="cpu"); ad=P.inject(pipe.unet,d["rank"],mode="vanilla"); P.set_Qs(ad,d["Qs"])
        imgs=[pipe(p,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0] for p in prompts]
        rows.append(imgs); names.append(name)
        print(f"[gallery] {name}",flush=True)
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    if not rows: print("no concepts"); return
    w,h=rows[0][0].size; sc=200; W=int(w*sc/h)
    g=Image.new("RGB",(4*W+90, len(rows)*sc),(255,255,255)); d=ImageDraw.Draw(g)
    for r,(imgs,nm) in enumerate(zip(rows,names)):
        for c,im in enumerate(imgs): g.paste(im.resize((W,sc)),(90+c*W if False else c*W+90, r*sc))
        d.text((4,r*sc+sc//2),nm,fill=(0,0,0))
    g.save(f"{G}/samples/gallery_single_concept.png")
    print(f"\ngallery -> samples/gallery_single_concept.png ({len(rows)} concepts × 4 prompts)\nGALLERY_DONE")
if __name__=="__main__": main()
