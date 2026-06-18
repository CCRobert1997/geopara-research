#!/usr/bin/env python3
"""Joint orthogonalized reductive training over a λ sweep (in-process, one λ per outer iter).
Measures overlap(λ) and saves per-concept Qi. Logs per-concept rolling loss. system=GeoPaRa.
Usage: train_ortho.py <lams csv> <steps>   e.g. train_ortho.py 0,0.3,1,3 800"""
import sys, os, time, glob
import torch, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ortho_soft as O
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
CONC=[("dog","a photo of sks dog"),("pink_sunglasses","a photo of sks sunglasses"),
      ("backpack","a photo of sks backpack"),("style_watercolor","an artwork in sks style")]
NAMES=["dog","sunglasses","backpack","watercolor"]; R=8
dev="cuda"
def load_imgs(d,s=512):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{d}/*.jpg")+glob.glob(f"{d}/*.png")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
lams=[float(x) for x in sys.argv[1].split(",")]; STEPS=int(sys.argv[2]) if len(sys.argv)>2 else 800
pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
vae,te,tok=pipe.vae.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
sched=DDPMScheduler.from_config(pipe.scheduler.config)
for m in (vae,te): m.requires_grad_(False); m.eval()
imgs={d:load_imgs(f"{G}/data/{d}").to(dev) for d,_ in CONC}
embs={}
for d,p in CONC:
    ids=tok(p,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
    with torch.no_grad(): embs[d]=te(ids)[0]
k=len(CONC)
import json; sweep=[]
for lam in lams:
    torch.manual_seed(0)
    unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to(dev)
    unet.requires_grad_(False); unet.eval()
    ad=O.inject_ortho(unet,k,R); opt=torch.optim.Adam(O.params(ad),lr=1e-4)
    t0=time.time(); roll={i:[] for i in range(k)}
    for step in range(STEPS):
        i=step%k; d=CONC[i][0]; O.set_active(ad,i)
        x=imgs[d][torch.randint(0,imgs[d].shape[0],(1,)).item()][None]
        with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
        noise=torch.randn_like(lat); ts=torch.randint(0,1000,(1,),device=dev).long()
        pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=embs[d]).sample
        ldiff=F.mse_loss(pred,noise)
        loss = ldiff + lam*O.ortho_penalty(ad) if lam>0 else ldiff
        opt.zero_grad(); loss.backward(); opt.step(); roll[i].append(ldiff.item())
    ov=O.mean_overlap(ad)
    for i in range(k):
        torch.save({"Qs":O.export_concept_Qs(ad,i),"rank":R,"cls":NAMES[i],"lam":lam},
                   f"{G}/ckpts/ortho_lam{lam}_{NAMES[i]}_r{R}.pt")
    pcl={NAMES[i]:round(sum(roll[i][-20:])/max(1,len(roll[i][-20:])),4) for i in range(k)}
    sweep.append({"lam":lam,"overlap":round(ov,4),"per_concept_loss":pcl})
    print(f"[lam={lam}] overlap={ov:.4f}  per-concept loss={pcl}  ({time.time()-t0:.0f}s)",flush=True)
    del unet,ad,opt; torch.cuda.empty_cache()
os.makedirs(f"{G}/results",exist_ok=True); json.dump(sweep,open(f"{G}/results/ortho_lambda_sweep.json","w"),indent=2)
print("ORTHO_SWEEP_DONE",flush=True)
