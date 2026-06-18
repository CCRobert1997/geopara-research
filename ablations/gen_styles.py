#!/usr/bin/env python3
"""Generate two coherent STYLE datasets with the SD1.5 base (varied subjects, fixed style) for the
content+style merge test. Self-contained/reproducible (no external download). Style concept = the
shared style across different subjects. system=GeoPaRa."""
import os, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"; DATA="/home/ubuntu/shangyu_comfyui/geopara_research/data"
NEG="blurry, low quality, jpeg artifacts, watermark, text, photo, photograph, realistic"
SUBJECTS=["a small house","a lone tree","a mountain lake","a sailboat","a vase of flowers","a quiet street"]
STYLES={"style_watercolor":"delicate watercolor painting, soft washes, visible paper texture, pastel palette",
        "style_sketch":"black and white pencil sketch, cross-hatching, hand-drawn lines, monochrome"}
pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float16,safety_checker=None,variant="fp16").to("cuda")
pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
for name,style in STYLES.items():
    d=f"{DATA}/{name}"; os.makedirs(d,exist_ok=True)
    for i,subj in enumerate(SUBJECTS):
        img=pipe(f"{subj}, {style}", negative_prompt=NEG, num_inference_steps=40, guidance_scale=8.0,
                 generator=torch.Generator("cuda").manual_seed(100+i)).images[0]
        img.save(f"{d}/{i:02d}.png")
    print(f"{name}: {len(os.listdir(d))} images")
print("STYLES_DONE")
