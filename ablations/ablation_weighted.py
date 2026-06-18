#!/usr/bin/env python3
"""APPENDIX — weighted merge: GeoMerge supports principled per-concept weights wᵢ (γ-cap does not).
Sweep w for a 2-concept merge; show per-concept CLIP-I tracks the weight (controllable strength).
MEASURED. system=GeoPaRa."""
import sys, os, json, torch
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
A=("dog","a photo of sks dog","data/dog"); B=("sunglasses","a photo of sks sunglasses","data/pink_sunglasses")
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def main():
    R=8; rp=8; suffix="indep"
    QA=torch.load(f"{G}/ckpts/{A[0]}_{suffix}_r{R}.pt",map_location="cpu")["Qs"]
    QB=torch.load(f"{G}/ckpts/{B[0]}_{suffix}_r{R}.pt",map_location="cpu")["Qs"]
    layers=[L for L in QA if L in QB]; rA=M.load_folder(f"{G}/{A[2]}"); rB=M.load_folder(f"{G}/{B[2]}")
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    rows=[]; cols=[]
    print("# weighted GeoMerge: w_dog swept (w_sun=1); per-concept CLIP-I should track weight")
    for w in [0.25,0.5,1.0,2.0,4.0]:
        merged={L:geo_merge([QA[L],QB[L]],[w,1.0],rp) for L in layers}; ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged)
        ia=[pipe(A[1],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0]]
        ib=[pipe(B[1],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0]]
        ca=M.clip_i(ia,rA); cb=M.clip_i(ib,rB)
        rows.append({"w_dog":w,"clip_i_dog":round(ca,3),"clip_i_sunglasses":round(cb,3)})
        cols += [ia[0],ib[0]]
        print(f"  w_dog={w:<5}: CLIP-I dog={ca:.3f}  sunglasses={cb:.3f}",flush=True)
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    w0,h0=cols[0].size; g=Image.new("RGB",(2*w0,5*h0),(255,255,255))
    for i,im in enumerate(cols): g.paste(im,((i%2)*w0,(i//2)*h0))
    g.save(f"{G}/samples/weighted_merge_sweep.png")
    json.dump(rows,open(f"{G}/results/weighted_merge.json","w"),indent=2)
    print(f"\n  gallery -> samples/weighted_merge_sweep.png\nWEIGHTED_DONE")
if __name__=="__main__": main()
