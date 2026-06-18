#!/usr/bin/env python3
"""P-1 lr-robustness (the decisive C1 test): does GeoPaRa (Stiefel retraction) stay STABLE under
high lr where vanilla PaRa (free B) drifts / diverges? Sweep lr; measure final cond(B), final loss,
divergence. The C1 contribution (Riemannian optimization removing the GL(r) gauge) should show here.
In-process, 1 seed, 300 steps/lr. MEASURED. system=GeoPaRa."""
import sys, os, glob, math
import torch, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"
RES="/home/ubuntu/shangyu_comfyui/geopara_research/results"; os.makedirs(RES,exist_ok=True)
dev="cuda"; RANK=4; STEPS=300
def load_imgs(d,s=512):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{d}/*.jpg")+glob.glob(f"{d}/*.png")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
def cond_of(ad):
    cs=[]
    with torch.no_grad():
        for _,a in ad:
            M=a.B if a.mode=="vanilla" else a.Q; s=torch.linalg.svdvals(M.float()); cs.append((s[0]/s[-1].clamp_min(1e-9)).item())
    return sum(cs)/len(cs)
pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
vae,te,tok=pipe.vae.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
sched=DDPMScheduler.from_config(pipe.scheduler.config)
for m in (vae,te): m.requires_grad_(False); m.eval()
imgs=load_imgs("/home/ubuntu/shangyu_comfyui/geopara_research/data/dog").to(dev)
ids=tok("a photo of sks dog",padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
with torch.no_grad(): emb=te(ids)[0]
import csv
out=open(f"{RES}/p1_lr_robust.csv","w",newline=""); wr=csv.writer(out); wr.writerow(["lr","mode","final_loss","final_cond","diverged"])
print(f"{'lr':>8} {'mode':>8} {'final_loss':>11} {'final_cond':>11} {'diverged':>9}")
for lr in [1e-3, 3e-3, 1e-2, 3e-2]:
    for mode in ["vanilla","geo"]:
        torch.manual_seed(0)
        unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to(dev)
        unet.requires_grad_(False); unet.eval()
        ad=P.inject(unet,RANK,mode=mode,init="random"); ps=P.adapter_params(ad)
        opt=(__import__("geoopt").optim.RiemannianAdam(ps,lr=lr) if mode=="geo" else torch.optim.Adam(ps,lr=lr))
        diverged=False; last=[]
        for step in range(STEPS):
            i=torch.randint(0,imgs.shape[0],(1,)).item(); x=imgs[i:i+1]
            with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
            noise=torch.randn_like(lat); ts=torch.randint(0,1000,(1,),device=dev).long()
            pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=emb).sample
            loss=F.mse_loss(pred,noise)
            if not math.isfinite(loss.item()) or loss.item()>5: diverged=True
            opt.zero_grad(); loss.backward(); opt.step(); last.append(loss.item())
        fl=sum(last[-30:])/30; fc=cond_of(ad)
        wr.writerow([lr,mode,round(fl,4),round(fc,3),diverged])
        print(f"{lr:>8.4f} {mode:>8} {fl:>11.4f} {fc:>11.3f} {str(diverged):>9}",flush=True)
        del unet,ad,ps,opt; torch.cuda.empty_cache()
out.close(); print("P1_LR_DONE",flush=True)
