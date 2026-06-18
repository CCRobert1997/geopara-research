#!/usr/bin/env python3
"""E2 bake-off (SDXL): GeoPaRa (reductive + GeoMerge) vs naive LoRA-sum vs Orthogonal-Adaptation-sum, on the
SAME multi-concept tasks. Every method applied as a weight-mod on the to_q/k/v/out.0 Linears so it's
apples-to-apples (GeoPaRa: W_eff=(I-QQᵀ)W₀; additive: W_eff=W₀+ΣΔ). Per-concept CLIP-I/DINO-I (mean+worst) +
all-present, 8 seeds. ZipLoRA handled in ziplora_merge.py (its merger needs training). MEASURED; honest.
Pre-registered E2: GeoPaRa ties-or-beats additive on WORST-CASE (worst-concept fidelity / all-present)
WITHOUT per-pair learned coeffs. Losing on content+style is allowed & reported. Out: results/e2_bakeoff.json
Usage: eval_e2_bakeoff.py <rank> [rp]
"""
import os, sys, json, statistics
os.environ.setdefault("HF_HOME", "/home/ubuntu/shangyu_comfyui/hf_cache")
import torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SDXL="stabilityai/stable-diffusion-xl-base-1.0"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; SIZE=768; SEEDS=list(range(1,9))
CONC={"dog":dict(ref="data/dog",obj="a dog"),"sunglasses":dict(ref="data/pink_sunglasses",obj="sunglasses"),
      "teapot":dict(ref="data/teapot",obj="a teapot"),"backpack":dict(ref="data/backpack",obj="a backpack"),
      "watercolor":dict(ref="data/style_watercolor",obj="a watercolor painting",style=True),
      "sketch":dict(ref="data/style_sketch",obj="a pencil sketch",style=True)}
TASKS=[(["dog","sunglasses"],"a photo of sks dog wearing sks sunglasses"),
       (["dog","backpack"],"a photo of sks dog carrying a sks backpack"),
       (["dog","watercolor"],"a sks dog in sks watercolor style"),
       (["teapot","sketch"],"a sks teapot in sks pencil sketch style")]
def geo_merge(Qs,rp):
    C=torch.cat(Qs,dim=1); U,_,_=torch.linalg.svd(C,full_matrices=False); return U[:,:rp]
def gamma_cap(Qs,rp): return torch.linalg.qr(torch.cat(Qs,dim=1)).Q[:,:rp]
def main():
    R=int(sys.argv[1]) if len(sys.argv)>1 else 8; RP=int(sys.argv[2]) if len(sys.argv)>2 else 4
    pipe=StableDiffusionXLPipeline.from_pretrained(SDXL,torch_dtype=torch.float16,variant="fp16",use_safetensors=True).to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    # target Linears + W0 snapshot (fp32)
    import torch.nn as nn
    tgt={}; W0={}
    for name,mod in pipe.unet.named_modules():
        if isinstance(mod,nn.Linear) and name.endswith(("to_q","to_k","to_v","to_out.0")):
            tgt[name]=mod; W0[name]=mod.weight.data.float().cpu().clone()   # CPU snapshot; deltas/Qs are CPU too
    def load(method_suffix):  # -> {concept:{layer:tensor}}
        d={}
        for c in CONC:
            f=f"{G}/ckpts/{c}_{method_suffix}_r{R}.pt"
            if os.path.exists(f): d[c]=torch.load(f,map_location="cpu")[("Qs" if method_suffix=="sdxl" else "deltas")]
        return d
    QS=load("sdxl"); DL=load("sdxllora"); DO=load("sdxlortho")
    refs={c:M.load_folder(f"{G}/{CONC[c]['ref']}") for c in CONC}
    def apply(effmap):  # effmap: {layer: W_eff fp32 on CPU}; sets weights on the module's device
        for name,W in effmap.items(): tgt[name].weight.data=W.to(tgt[name].weight.device,tgt[name].weight.dtype)
    def restore():
        for name in tgt: tgt[name].weight.data=W0[name].to(tgt[name].weight.device,tgt[name].weight.dtype)
    def render(prompt):
        return [pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,height=SIZE,width=SIZE,
                     generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in SEEDS]
    def score(ims,names):
        per={}; ap=sum(1 for im in ims if all(M.presence(im,CONC[n]["obj"])>0.5 for n in names))/len(ims)
        for n in names:
            per[n]={"clip_i":round(M.clip_i(ims,refs[n]),3),"dino_i":round(M.dino_i(ims,refs[n]) or 0,3)}
        worst_ci=min(per[n]["clip_i"] for n in names); worst_di=min(per[n]["dino_i"] for n in names)
        mean_ci=round(statistics.mean(per[n]["clip_i"] for n in names),3)
        return {"all_present":round(ap,3),"worst_clip_i":round(worst_ci,3),"worst_dino_i":round(worst_di,3),"mean_clip_i":mean_ci,"per":per}
    out=[]
    for names,prompt in TASKS:
        layers=[L for L in W0 if all(L in QS.get(n,{}) for n in names)]
        row={"concepts":names,"prompt":prompt,"methods":{}}
        # methods as effmaps
        def eff_geo(fn):
            return {L: W0[L]-(lambda Qm: Qm@(Qm.t()@W0[L]))(fn([QS[n][L] for n in names],RP)) for L in layers}
        def eff_sum(D):
            return {L: W0[L]+sum(D[n][L].float() for n in names) for L in layers if all(n in D and L in D[n] for n in names)}
        methods={"geopara_geomerge":eff_geo(geo_merge),"geopara_gammacap":eff_geo(gamma_cap)}
        if all(n in DL for n in names): methods["lora_naive_sum"]=eff_sum(DL)
        if all(n in DO for n in names): methods["ortho_adapt_sum"]=eff_sum(DO)
        for mname,effmap in methods.items():
            apply(effmap); ims=render(prompt); restore()
            sc=score(ims,names); row["methods"][mname]=sc
            print(f"  {'+'.join(names):22s} {mname:18s}: all-present={sc['all_present']:.3f} worstDINO={sc['worst_dino_i']:.3f} worstCLIP={sc['worst_clip_i']:.3f}",flush=True)
        out.append(row)
    json.dump(out,open(f"{G}/results/e2_bakeoff.json","w"),indent=2)
    print("E2_BAKEOFF_DONE")
if __name__=="__main__": main()
