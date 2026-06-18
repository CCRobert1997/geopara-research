#!/usr/bin/env python3
"""DreamBooth trainer for the PaRa reductive adapter on SD1.5 (instance-only, minimal).
Usage: train_para.py <concept_dir> <class_word> <out_ckpt> [--rank 4 --steps 800 --lr 1e-4 --mode vanilla --init random]
Saves per-layer orthonormal Q for the merge experiment. MEASURED loss curve. system=GeoPaRa."""
import sys, os, time, argparse, glob
import torch, torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler
sys.path.insert(0, os.path.dirname(__file__))
import para_sd15 as P

SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"

def load_imgs(d, size=512):
    tf=T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{d}/*.jpg")+glob.glob(f"{d}/*.jpeg")+glob.glob(f"{d}/*.png"))
    return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])  # (N,3,H,W) in [-1,1]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("concept"); ap.add_argument("cls"); ap.add_argument("out")
    ap.add_argument("--rank",type=int,default=4); ap.add_argument("--steps",type=int,default=800)
    ap.add_argument("--lr",type=float,default=1e-4); ap.add_argument("--mode",default="vanilla")
    ap.add_argument("--init",default="random"); ap.add_argument("--seed",type=int,default=0)
    a=ap.parse_args(); torch.manual_seed(a.seed)
    dev="cuda"
    pipe=StableDiffusionPipeline.from_pretrained(SD, torch_dtype=torch.float32, safety_checker=None, variant="fp16")
    vae,unet,te,tok=pipe.vae.to(dev),pipe.unet.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
    sched=DDPMScheduler.from_config(pipe.scheduler.config)
    for m in (vae,unet,te): m.requires_grad_(False); m.eval()
    adapted=P.inject(unet, a.rank, mode=a.mode, init=a.init)
    params=P.adapter_params(adapted)
    print(f"# train {a.concept} cls='{a.cls}' rank={a.rank} steps={a.steps} lr={a.lr} mode={a.mode} init={a.init}")
    print(f"# adapted {len(adapted)} attention Linears; trainable adapter params={sum(p.numel() for p in params)}")
    if a.mode=="geo":
        import geoopt; opt=geoopt.optim.RiemannianAdam(params, lr=a.lr)
    else:
        opt=torch.optim.Adam(params, lr=a.lr)
    imgs=load_imgs(a.concept).to(dev)
    prompt=f"a photo of sks {a.cls}"
    ids=tok(prompt,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
    with torch.no_grad(): emb=te(ids)[0]  # (1,77,768)
    t0=time.time(); losses=[]
    for step in range(a.steps):
        i=torch.randint(0,imgs.shape[0],(1,)).item(); x=imgs[i:i+1]
        with torch.no_grad():
            lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
        noise=torch.randn_like(lat)
        ts=torch.randint(0,sched.config.num_train_timesteps,(1,),device=dev).long()
        noisy=sched.add_noise(lat,noise,ts)
        pred=unet(noisy,ts,encoder_hidden_states=emb).sample
        loss=F.mse_loss(pred,noise)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if step%50==0 or step==a.steps-1:
            print(f"  step {step:4d}  loss {sum(losses[-50:])/len(losses[-50:]):.4f}  ({time.time()-t0:.0f}s)",flush=True)
    Qs=P.export_Qs(adapted)
    torch.save({"Qs":Qs,"rank":a.rank,"cls":a.cls,"concept":a.concept,"mode":a.mode,
                "loss_last50":sum(losses[-50:])/50}, a.out)
    print(f"saved {len(Qs)} layer-Qs -> {a.out}  | final loss(50)={sum(losses[-50:])/50:.4f}  | {time.time()-t0:.0f}s")

if __name__=="__main__": main()
