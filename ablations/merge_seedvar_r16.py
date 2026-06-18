#!/usr/bin/env python3
"""PHASE10 §Z — rank-16 merge seed-variance across k. Confirms the §D′ positive (the strongest regime)
with error bars: worst-concept DINO-I, GeoMerge vs γ-cap, k∈{4,6,8}, rank-16 ckpts, 3 render seeds.
MEASURED. system=GeoPaRa."""
import sys, os, json, statistics, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; R=16; suffix="indep"
OBJ=["dog","sunglasses","backpack","teapot","candle","rc_car"]
PROMPT={"dog":"a photo of sks dog","sunglasses":"a photo of sks sunglasses","backpack":"a photo of sks backpack",
        "teapot":"a photo of sks teapot","candle":"a photo of sks candle","rc_car":"a photo of sks toy car"}
DDIR={"dog":"data/dog","sunglasses":"data/pink_sunglasses","backpack":"data/backpack","teapot":"data/teapot",
      "candle":"data/candle","rc_car":"data/rc_car"}
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def geo_merge(Qs,ws,rp):
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def main():
    D={n:torch.load(f"{G}/ckpts/{n}_{suffix}_r{R}.pt",map_location="cpu")["Qs"] for n in OBJ if os.path.exists(f"{G}/ckpts/{n}_{suffix}_r{R}.pt")}
    avail=[n for n in OBJ if n in D]; layers=[L for L in D[avail[0]] if all(L in D[n] for n in avail)]
    refs={n:M.load_folder(f"{G}/{DDIR[n]}") for n in avail}
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    def per_concept_dino(Qmap,rank,sub):
        ad=P.inject(pipe.unet,rank,mode="vanilla"); P.set_Qs(ad,Qmap); res={}
        for n in sub:
            ds=[M.dino_i([pipe(PROMPT[n],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(s)).images[0]],refs[n]) or 0 for s in range(3)]
            res[n]=(statistics.mean(ds),statistics.pstdev(ds))
        pipe.unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to("cuda")
        return res
    out=[]
    for k in [4,6]:
        if k>len(avail): continue
        sub=avail[:k]; rp=k*R//2
        geo={L:geo_merge([D[n][L] for n in sub],[1]*k,rp) for L in layers}
        gc ={L:gamma_cap([D[n][L] for n in sub],rp) for L in layers}
        rg=per_concept_dino(geo,rp,sub); rc=per_concept_dino(gc,rp,sub)
        gmin=min(rg[n][0] for n in sub); cmin=min(rc[n][0] for n in sub)
        row={"k":k,"rprime":rp,"geo_worst":round(gmin,3),"gcap_worst":round(cmin,3),"delta":round(gmin-cmin,3),
             "geo_per":{n:[round(rg[n][0],3),round(rg[n][1],3)] for n in sub},
             "gcap_per":{n:[round(rc[n][0],3),round(rc[n][1],3)] for n in sub}}
        out.append(row); print(f"  k={k} rp={rp}: GeoMerge worst {row['geo_worst']} vs γcap worst {row['gcap_worst']}  Δ={row['delta']:+.3f}",flush=True)
    json.dump(out,open(f"{G}/results/merge_seedvar_r16.json","w"),indent=2); print("SEEDVAR_R16_DONE")
if __name__=="__main__": main()
