#!/usr/bin/env python3
"""Independent-init concept set: train each concept SEPARATELY with a DISTINCT seed → independent
subspaces (low overlap) WITHOUT joint-training's fidelity cost. The clean benchmark foundation +
the improvement Round 3 didn't isolate. Saves {concept}_indep_r{R}.pt. system=GeoPaRa."""
import sys, os, time, glob
import torch, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"; CK=f"{G}/ckpts"
# (name, class-word, data-dir, distinct seed)
CONC=[("dog","dog","dog",1),("sunglasses","sunglasses","pink_sunglasses",2),("backpack","backpack","backpack",3),
      ("watercolor","style","style_watercolor",4),("sketch","style","style_sketch",5),
      ("teapot","teapot","teapot",6),("candle","candle","candle",7),("rc_car","toy car","rc_car",8)]
dev="cuda"; RANKS=[int(x) for x in os.environ.get("RANKS","8,4").split(",")]
def load_imgs(d,s=512):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{G}/data/{d}/*.jpg")+glob.glob(f"{G}/data/{d}/*.png")+glob.glob(f"{G}/data/{d}/*.jpeg")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
vae,te,tok=pipe.vae.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
sched=DDPMScheduler.from_config(pipe.scheduler.config)
for m in (vae,te): m.requires_grad_(False); m.eval()
cache={d:load_imgs(d).to(dev) for _,_,d,_ in CONC if os.path.isdir(f"{G}/data/{d}")}
for R in RANKS:
    for name,cls,ddir,seed in CONC:
        out=f"{CK}/{name}_indep_r{R}.pt"
        if os.path.exists(out): print(f"[skip] {out}",flush=True); continue
        if ddir not in cache: print(f"[nodata] {ddir}",flush=True); continue
        t0=time.time(); torch.manual_seed(seed)   # DISTINCT seed -> independent init
        unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to(dev)
        unet.requires_grad_(False); unet.eval()
        ad=P.inject(unet,R,mode="vanilla",init="random"); ps=P.adapter_params(ad); opt=torch.optim.Adam(ps,lr=1e-4)
        prompt=f"an artwork in sks style" if cls=="style" else f"a photo of sks {cls}"
        ids=tok(prompt,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
        with torch.no_grad(): emb=te(ids)[0]
        imgs=cache[ddir]; last=[]
        for step in range(800):
            i=torch.randint(0,imgs.shape[0],(1,)).item(); x=imgs[i:i+1]
            with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
            noise=torch.randn_like(lat); ts=torch.randint(0,1000,(1,),device=dev).long()
            pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=emb).sample
            loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step(); last.append(loss.item())
        torch.save({"Qs":P.export_Qs(ad),"rank":R,"cls":cls,"seed":seed,"prompt":prompt,"loss_last50":sum(last[-50:])/50}, out)
        print(f"[saved] {out} loss(50)={sum(last[-50:])/50:.4f} {time.time()-t0:.0f}s",flush=True)
        del unet,ad,ps,opt; torch.cuda.empty_cache()
print("INDEP_DONE",flush=True)
