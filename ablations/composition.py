#!/usr/bin/env python3
"""IMPROVEMENT ATTEMPT — multi-concept COMPOSITION: generate all concepts together; a dropped concept
= a MISSING object (un-floored, visible). Per-object presence (CLIP) + 'all present' success rate.
GeoMerge vs γ-cap under rank budget. Usage: composition.py [suffix] [rank]   MEASURED. system=GeoPaRa."""
import sys, os, json, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"
# composition tasks: (concept-names, prompt, object-words for presence)
TASKS=[(["dog","sunglasses"],"a photo of sks dog wearing sks sunglasses",["a dog","sunglasses"]),
       (["dog","backpack"],"a photo of sks dog next to a sks backpack",["a dog","a backpack"]),
       (["sunglasses","teapot"],"sks sunglasses resting on a sks teapot",["sunglasses","a teapot"]),
       (["dog","sunglasses","backpack"],"a sks dog wearing sks sunglasses with a sks backpack",["a dog","sunglasses","a backpack"]),
       (["dog","sunglasses","teapot","candle"],"a sks dog with sks sunglasses, a sks teapot and a sks candle",["a dog","sunglasses","a teapot","a candle"])]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def main():
    suffix=sys.argv[1] if len(sys.argv)>1 else "indep"; R=int(sys.argv[2]) if len(sys.argv)>2 else 8
    def ck(n): return f"{G}/ckpts/{n}_{suffix}_r{R}.pt" if suffix else f"{G}/ckpts/{n}_r{R}.pt"
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    rows=[]
    print(f"# composition (suffix={suffix} rank={R}); presence>0.5 = object present")
    for names,prompt,objs in TASKS:
        if not all(os.path.exists(ck(n)) for n in names): print(f"  [skip] {names} (missing ckpt)"); continue
        k=len(names); Q={n:torch.load(ck(n),map_location="cpu")["Qs"] for n in names}
        layers=[L for L in Q[names[0]] if all(L in Q[n] for n in names)]
        rp=max(8, k*R//2)   # rank budget (compressed)
        cell={}
        for method,fn in [("geomerge",lambda L:geo_merge([Q[n][L] for n in names],[1]*k,rp)),
                          ("gammacap",lambda L:gamma_cap([Q[n][L] for n in names],rp))]:
            merged={L:fn(L) for L in layers}; ad=P.inject(pipe.unet,rp,mode="vanilla"); P.set_Qs(ad,merged)
            # 4 seeds for a success rate
            present=[]; ims=[]
            for s in (1,2,3,4):
                im=pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.5,generator=torch.Generator("cuda").manual_seed(s)).images[0]
                ims.append(im); pres=[M.presence(im,o) for o in objs]; present.append(all(p>0.5 for p in pres))
            succ=sum(present)/len(present)
            meanpres={objs[j]:round(sum(M.presence(ims[si],objs[j]) for si in range(4))/4,3) for j in range(k)}
            cell[method]={"all_present_rate":round(succ,3),"mean_presence":meanpres}
            from PIL import Image as I; w,h=ims[0].size; g=I.new("RGB",(w*4,h)); [g.paste(im,(i*w,0)) for i,im in enumerate(ims)]
            g.save(f"{G}/samples/comp_{'_'.join(names)}_{method}.png")
            print(f"  {('+'.join(names)):28s} {method:9s}: all-present={succ:.2f}  presence={meanpres}",flush=True)
            pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
        d=round(cell["geomerge"]["all_present_rate"]-cell["gammacap"]["all_present_rate"],3)
        print(f"    Δ all-present (GeoMerge - γcap) = {d:+.3f}  (GO: +0.20)")
        rows.append({"concepts":names,"rprime":rp,"geomerge":cell["geomerge"],"gammacap":cell["gammacap"],"delta_all_present":d})
    json.dump(rows,open(f"{G}/results/composition_{suffix}.json","w"),indent=2)
    print(f"\ncomposition -> {G}/results/composition_{suffix}.json\nCOMP_DONE")
if __name__=="__main__": main()
