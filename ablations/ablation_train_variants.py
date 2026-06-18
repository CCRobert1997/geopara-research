#!/usr/bin/env python3
"""APPENDIX training ablations (in-process): layer-subset, init, seed-variance — single-concept fidelity.
MEASURED (CLIP-I + DINO-I vs refs). system=GeoPaRa."""
import sys, os, time, glob, json, statistics
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; dev="cuda"
CONC=("dog","dog","data/dog","a photo of sks dog"); R=8
def load_imgs(d,s=512):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{G}/{d}/*.jpg")+glob.glob(f"{G}/{d}/*.png")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
def inject_filtered(unet,r,init,which):
    """which: all | cross(attn2) | self(attn1)."""
    ad=[]
    for name,mod in list(unet.named_modules()):
        if isinstance(mod,nn.Linear) and name.endswith(("to_q","to_k","to_v","to_out.0")):
            if which=="cross" and "attn2" not in name: continue
            if which=="self" and "attn1" not in name: continue
            parent=unet.get_submodule(name.rsplit(".",1)[0]); attr=name.rsplit(".",1)[1]
            m=P.PaRaLinear(mod,r,mode="vanilla",init=init).to(mod.weight.device); setattr(parent,attr,m); ad.append((name,m))
    return ad
pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
vae,te,tok=pipe.vae.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
sched=DDPMScheduler.from_config(pipe.scheduler.config)
for m in (vae,te): m.requires_grad_(False); m.eval()
imgs=load_imgs(CONC[2]).to(dev); refs=M.load_folder(f"{G}/{CONC[2]}")
ids=tok(CONC[3],padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
with torch.no_grad(): emb=te(ids)[0]
def train_eval(init,which,seed):
    torch.manual_seed(seed)
    unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to(dev)
    unet.requires_grad_(False); unet.eval()
    ad=inject_filtered(unet,R,init,which); ps=P.adapter_params(ad); opt=torch.optim.Adam(ps,lr=1e-4)
    last=[]
    for step in range(800):
        x=imgs[torch.randint(0,imgs.shape[0],(1,)).item()][None]
        with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
        noise=torch.randn_like(lat); ts=torch.randint(0,1000,(1,),device=dev).long()
        pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=emb).sample
        loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step(); last.append(loss.item())
    # sample + metrics
    pipe.unet=unet; pipe.scheduler=DPMSolverMultistepScheduler.from_config(DDPMScheduler.from_config(StableDiffusionPipeline.from_pretrained(SD).scheduler.config).config,algorithm_type="dpmsolver++",use_karras_sigmas=True) if False else DPMSolverMultistepScheduler.from_config(sched.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
    sm=[pipe(CONC[3],negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(1)).images[0] for _ in range(3)]
    ci=M.clip_i(sm,refs); di=M.dino_i(sm,refs) or 0
    nparams=sum(p.numel() for p in ps)
    del unet,ad,ps,opt; torch.cuda.empty_cache()
    return round(ci,3),round(di,3),round(sum(last[-50:])/50,4),len(refs) and nparams
out={"layers":{},"init":{},"seed_variance":{}}
print("# layer-subset ablation (init=random, seed=0)")
for which in ["all","cross","self"]:
    ci,di,ls,npar=train_eval("random",which,0); out["layers"][which]={"clip_i":ci,"dino_i":di,"loss":ls,"params":npar}
    print(f"  {which:5s}: CLIP-I={ci} DINO-I={di} loss={ls} params={npar}",flush=True)
print("# init ablation (which=all, seed=0)")
for init in ["random","wsv"]:
    ci,di,ls,npar=train_eval(init,"all",0); out["init"][init]={"clip_i":ci,"dino_i":di,"loss":ls}
    print(f"  {init:7s}: CLIP-I={ci} DINO-I={di} loss={ls}",flush=True)
print("# seed-variance (random,all, 5 seeds)")
cis=[]
for s in range(5):
    ci,di,ls,npar=train_eval("random","all",s); cis.append(ci); print(f"  seed{s}: CLIP-I={ci}",flush=True)
out["seed_variance"]={"clip_i_mean":round(statistics.mean(cis),3),"clip_i_std":round(statistics.pstdev(cis),4),"vals":cis}
print(f"  => CLIP-I {statistics.mean(cis):.3f} ± {statistics.pstdev(cis):.4f}")
json.dump(out,open(f"{G}/results/ablation_train_variants.json","w"),indent=2)
print("VARIANTS_DONE")
