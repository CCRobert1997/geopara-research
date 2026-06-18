#!/usr/bin/env python3
"""Train STYLE reductive adapters (watercolor, sketch) at rank 4 & 8. In-process (no GPU race).
Instance prompt 'an artwork in sks style'. system=GeoPaRa."""
import sys, os, time, glob, torch, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"; CK="/home/ubuntu/shangyu_comfyui/geopara_research/ckpts"; DATA="/home/ubuntu/shangyu_comfyui/geopara_research/data"
STYLES=[("style_watercolor","watercolor"),("style_sketch","sketch")]
dev="cuda"
def load_imgs(d,s=512):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{d}/*.png")+glob.glob(f"{d}/*.jpg")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
vae,te,tok=pipe.vae.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
sched=DDPMScheduler.from_config(pipe.scheduler.config)
for m in (vae,te): m.requires_grad_(False); m.eval()
cache={d:load_imgs(f"{DATA}/{d}").to(dev) for d,_ in STYLES}
for R in [4,8]:
    for ddir,name in STYLES:
        out=f"{CK}/{name}_r{R}.pt"
        if os.path.exists(out): print(f"[skip] {out}",flush=True); continue
        t0=time.time(); torch.manual_seed(0)
        unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to(dev)
        unet.requires_grad_(False); unet.eval()
        ad=P.inject(unet,R,mode="vanilla",init="random"); ps=P.adapter_params(ad); opt=torch.optim.Adam(ps,lr=1e-4)
        ids=tok("an artwork in sks style",padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
        with torch.no_grad(): emb=te(ids)[0]
        imgs=cache[ddir]; last=[]
        for step in range(800):
            i=torch.randint(0,imgs.shape[0],(1,)).item(); x=imgs[i:i+1]
            with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
            noise=torch.randn_like(lat); ts=torch.randint(0,1000,(1,),device=dev).long()
            pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=emb).sample
            loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step(); last.append(loss.item())
        torch.save({"Qs":P.export_Qs(ad),"rank":R,"cls":name,"loss_last50":sum(last[-50:])/50}, out)
        print(f"[saved] {out} loss(50)={sum(last[-50:])/50:.4f} {time.time()-t0:.0f}s",flush=True)
        del unet,ad,ps,opt; torch.cuda.empty_cache()
print("STYLES_TRAINED",flush=True)
