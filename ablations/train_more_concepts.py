#!/usr/bin/env python3
"""Download + train 3 more DreamBooth concepts (teapot, candle, rc_car) at rank 4 & 8 (in-process).
For the #concepts sweeps in the appendix. system=GeoPaRa."""
import sys, os, time, glob, shutil
import torch, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from huggingface_hub import hf_hub_download, list_repo_files
from diffusers import StableDiffusionPipeline, DDPMScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"; CK=f"{G}/ckpts"; DATA=f"{G}/data"
NEW=[("teapot","teapot"),("candle","candle"),("rc_car","toy car")]
dev="cuda"
# download
files=list_repo_files("google/dreambooth", repo_type="dataset")
for subj,_ in NEW:
    d=f"{DATA}/{subj}"
    if os.path.isdir(d) and len(os.listdir(d))>=4: continue
    os.makedirs(d,exist_ok=True)
    imgs=[f for f in files if f.startswith(f"dataset/{subj}/") and f.lower().endswith((".jpg",".jpeg",".png"))]
    for f in imgs[:5]:
        p=hf_hub_download("google/dreambooth", f, repo_type="dataset"); shutil.copy(p, f"{d}/{os.path.basename(f)}")
    print(f"downloaded {subj}: {len(os.listdir(d))}",flush=True)
def load_imgs(d,s=512):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{d}/*.jpg")+glob.glob(f"{d}/*.png")+glob.glob(f"{d}/*.jpeg")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
vae,te,tok=pipe.vae.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
sched=DDPMScheduler.from_config(pipe.scheduler.config)
for m in (vae,te): m.requires_grad_(False); m.eval()
cache={s:load_imgs(f"{DATA}/{s}").to(dev) for s,_ in NEW}
for R in [4,8]:
    for subj,cls in NEW:
        out=f"{CK}/{subj}_r{R}.pt"
        if os.path.exists(out): print(f"[skip] {out}",flush=True); continue
        t0=time.time(); torch.manual_seed(0)
        unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to(dev)
        unet.requires_grad_(False); unet.eval()
        ad=P.inject(unet,R,mode="vanilla",init="random"); ps=P.adapter_params(ad); opt=torch.optim.Adam(ps,lr=1e-4)
        ids=tok(f"a photo of sks {cls}",padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
        with torch.no_grad(): emb=te(ids)[0]
        imgs=cache[subj]; last=[]
        for step in range(800):
            i=torch.randint(0,imgs.shape[0],(1,)).item(); x=imgs[i:i+1]
            with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
            noise=torch.randn_like(lat); ts=torch.randint(0,1000,(1,),device=dev).long()
            pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=emb).sample
            loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step(); last.append(loss.item())
        torch.save({"Qs":P.export_Qs(ad),"rank":R,"cls":cls,"loss_last50":sum(last[-50:])/50}, out)
        print(f"[saved] {out} loss(50)={sum(last[-50:])/50:.4f} {time.time()-t0:.0f}s",flush=True)
        del unet,ad,ps,opt; torch.cuda.empty_cache()
print("MORE_CONCEPTS_DONE",flush=True)
