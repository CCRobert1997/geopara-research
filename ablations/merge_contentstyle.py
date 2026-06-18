#!/usr/bin/env python3
"""R1 image test — merge content(dog) + style, GeoMerge vs γ-cap, generate, measure CLIP-I per concept.
min-per-concept CLIP-I = min(content_sim, style_sim). HQ grids. MEASURED. system=GeoPaRa."""
import sys, os, json, glob, torch
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from transformers import CLIPModel, CLIPProcessor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"; CLIP=f"{G}/models/clip-b32"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
clip=CLIPModel.from_pretrained(CLIP).to("cuda").eval(); cproc=CLIPProcessor.from_pretrained(CLIP)
@torch.no_grad()
def emb_imgs(imgs):
    px=cproc(images=imgs,return_tensors="pt").to("cuda"); f=clip.get_image_features(**px); return f/f.norm(dim=-1,keepdim=True)
def ref_emb(folder):
    fs=sorted(glob.glob(f"{folder}/*.jpg")+glob.glob(f"{folder}/*.png"))
    return emb_imgs([Image.open(f).convert("RGB") for f in fs]).mean(0,keepdim=True)
def grid(imgs,cols):
    w,h=imgs[0].size; r=(len(imgs)+cols-1)//cols; g=Image.new("RGB",(cols*w,r*h),(255,255,255))
    for i,im in enumerate(imgs): g.paste(im,((i%cols)*w,(i//cols)*h));
    return g
def main():
    pairs=[("dog","style_watercolor","watercolor"),("dog","style_sketch","sketch")]
    prompts=["a photo of sks dog","a painting of sks dog","sks dog sitting in a garden"]
    ranks=[int(x) for x in os.environ.get("RANKS","4,8").split(",")]
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    metrics=[]
    for content,styledir,stylename in pairs:
        cref=ref_emb(f"{G}/data/{content}"); sref=ref_emb(f"{G}/data/{styledir}")
        for R in ranks:
            Qc=torch.load(f"{G}/ckpts/{content}_r{R}.pt",map_location="cpu")["Qs"]
            Qs=torch.load(f"{G}/ckpts/{stylename}_r{R}.pt",map_location="cpu")["Qs"]
            layers=[k for k in Qc if k in Qs]
            for method,fn in [("geomerge",lambda L:geo_merge([Qc[L],Qs[L]],[1,1],R)),
                              ("gammacap",lambda L:gamma_cap([Qc[L],Qs[L]],R))]:
                merged={L:fn(L) for L in layers}
                ad=P.inject(pipe.unet,R,mode="vanilla"); P.set_Qs(ad,merged)
                imgs=[pipe(p,negative_prompt=NEG,num_inference_steps=45,guidance_scale=7.0,
                           generator=torch.Generator("cuda").manual_seed(1)).images[0] for p in prompts]
                ge=emb_imgs(imgs)
                csim=(ge@cref.t()).mean().item(); ssim=(ge@sref.t()).mean().item()
                metrics.append({"pair":f"{content}+{stylename}","rank":R,"method":method,
                                "content_sim":round(csim,3),"style_sim":round(ssim,3),"min_sim":round(min(csim,ssim),3)})
                print(f"  {content}+{stylename} r{R} {method:9s}: content={csim:.3f} style={ssim:.3f} min={min(csim,ssim):.3f}",flush=True)
                grid(imgs,len(prompts)).save(f"{G}/samples/r1_{content}_{stylename}_r{R}_{method}.png")
                pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
    json.dump(metrics,open(f"{G}/results/r1_contentstyle_clip.json","w"),indent=2)
    # GeoMerge - gammacap min-sim delta per (pair,rank)
    print("\n## R1 min-per-concept CLIP-I: GeoMerge - γcap (GO needs >= +0.05)")
    import collections; by=collections.defaultdict(dict)
    for m in metrics: by[(m["pair"],m["rank"])][m["method"]]=m["min_sim"]
    for k,v in by.items():
        if "geomerge" in v and "gammacap" in v:
            print(f"  {k}: Δmin = {v['geomerge']-v['gammacap']:+.3f}")
    print("DONE")
if __name__=="__main__": main()
