#!/usr/bin/env python3
"""P-1 (C1 training geometry) — instrumented trainer: logs cond(B)/σ_min(B) drift + loss over steps,
for vanilla PaRa (B drifts) vs GeoPaRa (Stiefel Q, orthonormal => cond=1). Measures the optimization-
geometry claim (P3: same hypothesis class; benefit is conditioning/stability/seed-variance, NOT quality).
Usage: train_p1.py <concept> <cls> <mode vanilla|geo> <out_csv> [--rank 4 --steps 800 --lr 1e-4 --seed 0]
MEASURED. system=GeoPaRa."""
import sys, os, time, argparse, glob, csv
import torch, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler
sys.path.insert(0, os.path.dirname(__file__)); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"

def load_imgs(d,size=512):
    tf=T.Compose([T.Resize(size),T.CenterCrop(size),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{d}/*.jpg")+glob.glob(f"{d}/*.png")+glob.glob(f"{d}/*.jpeg"))
    return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])

def cond_stats(adapted):
    """mean condition number and σ_min of the *trainable* matrix (B for vanilla, Q for geo)."""
    conds=[]; smins=[]
    with torch.no_grad():
        for _,ad in adapted:
            M = ad.B if ad.mode=="vanilla" else ad.Q
            s=torch.linalg.svdvals(M.float())
            conds.append((s[0]/s[-1].clamp_min(1e-9)).item()); smins.append(s[-1].item())
    return sum(conds)/len(conds), sum(smins)/len(smins)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("concept"); ap.add_argument("cls"); ap.add_argument("mode"); ap.add_argument("out_csv")
    ap.add_argument("--rank",type=int,default=4); ap.add_argument("--steps",type=int,default=800)
    ap.add_argument("--lr",type=float,default=1e-4); ap.add_argument("--seed",type=int,default=0)
    a=ap.parse_args(); torch.manual_seed(a.seed); dev="cuda"
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
    vae,unet,te,tok=pipe.vae.to(dev),pipe.unet.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
    sched=DDPMScheduler.from_config(pipe.scheduler.config)
    for m in (vae,unet,te): m.requires_grad_(False); m.eval()
    adapted=P.inject(unet,a.rank,mode=a.mode,init="random"); params=P.adapter_params(adapted)
    if a.mode=="geo":
        import geoopt; opt=geoopt.optim.RiemannianAdam(params,lr=a.lr)
    else: opt=torch.optim.Adam(params,lr=a.lr)
    imgs=load_imgs(a.concept).to(dev)
    ids=tok(f"a photo of sks {a.cls}",padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
    with torch.no_grad(): emb=te(ids)[0]
    rows=[]; t0=time.time()
    for step in range(a.steps):
        i=torch.randint(0,imgs.shape[0],(1,)).item(); x=imgs[i:i+1]
        with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
        noise=torch.randn_like(lat); ts=torch.randint(0,sched.config.num_train_timesteps,(1,),device=dev).long()
        pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=emb).sample
        loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step()
        if step%25==0 or step==a.steps-1:
            c,sm=cond_stats(adapted); rows.append((step,loss.item(),c,sm))
            print(f"  [{a.mode} seed{a.seed}] step {step:4d} loss {loss.item():.4f} cond(B) {c:.2f} σmin {sm:.4f}",flush=True)
    with open(a.out_csv,"w",newline="") as f:
        w=csv.writer(f); w.writerow(["step","loss","cond_B","sigma_min","mode","seed"])
        for r in rows: w.writerow(list(r)+[a.mode,a.seed])
    torch.save({"Qs":P.export_Qs(adapted),"rank":a.rank,"cls":a.cls,"mode":a.mode,"seed":a.seed},
               a.out_csv.replace(".csv",".pt"))
    print(f"saved {a.out_csv} | {time.time()-t0:.0f}s | final cond(B)={rows[-1][2]:.2f} σmin={rows[-1][3]:.4f}")

if __name__=="__main__": main()
