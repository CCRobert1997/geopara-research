#!/usr/bin/env python3
"""P-1 (C1 training geometry) in-process: vanilla PaRa vs GeoPaRa(Stiefel) on dog, rank 4, 3 seeds.
Logs cond(B)/σ_min(B) drift + loss over steps. Tests P3: same hypothesis class (quality parity),
benefit = optimization geometry (conditioning/stability/seed-variance). MEASURED. system=GeoPaRa."""
import sys, os, time, glob, csv, json
import torch, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
SD="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15"
OUT="/home/ubuntu/shangyu_comfyui/geopara_research/results/p1"; CK="/home/ubuntu/shangyu_comfyui/geopara_research/ckpts"
os.makedirs(OUT,exist_ok=True)
dev="cuda"; CLS="dog"; DDIR="dog"; RANK=4; STEPS=600; LR=1e-4
def load_imgs(d,s=512):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{d}/*.jpg")+glob.glob(f"{d}/*.png"))
    return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
def cond_stats(ad):
    cs=[]; sm=[]
    with torch.no_grad():
        for _,a in ad:
            M=a.B if a.mode=="vanilla" else a.Q; s=torch.linalg.svdvals(M.float())
            cs.append((s[0]/s[-1].clamp_min(1e-9)).item()); sm.append(s[-1].item())
    return sum(cs)/len(cs), sum(sm)/len(sm)
pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
vae,te,tok=pipe.vae.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
sched=DDPMScheduler.from_config(pipe.scheduler.config)
for m in (vae,te): m.requires_grad_(False); m.eval()
imgs=load_imgs(f"/home/ubuntu/shangyu_comfyui/geopara_research/data/{DDIR}").to(dev)
ids=tok(f"a photo of sks {CLS}",padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
with torch.no_grad(): emb=te(ids)[0]
summary={}
TARGET=0.10  # loss threshold for steps-to-target (rolling mean of last 25)
for mode in ["vanilla","geo"]:
    finals=[]; conds=[]; s2t=[]
    for seed in [0,1,2]:
        torch.manual_seed(seed)
        unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to(dev)
        unet.requires_grad_(False); unet.eval()
        ad=P.inject(unet,RANK,mode=mode,init="random"); ps=P.adapter_params(ad)
        opt=(__import__("geoopt").optim.RiemannianAdam(ps,lr=LR) if mode=="geo" else torch.optim.Adam(ps,lr=LR))
        rows=[]; roll=[]; hit=None; t0=time.time()
        for step in range(STEPS):
            i=torch.randint(0,imgs.shape[0],(1,)).item(); x=imgs[i:i+1]
            with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
            noise=torch.randn_like(lat); ts=torch.randint(0,1000,(1,),device=dev).long()
            pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=emb).sample
            loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step()
            roll.append(loss.item()); roll=roll[-25:]
            if hit is None and len(roll)==25 and sum(roll)/25<TARGET: hit=step
            if step%25==0 or step==STEPS-1:
                c,smn=cond_stats(ad); rows.append((step,sum(roll)/len(roll),c,smn))
        with open(f"{OUT}/p1_{mode}_s{seed}.csv","w",newline="") as f:
            w=csv.writer(f); w.writerow(["step","loss_roll25","cond_B","sigma_min"]); [w.writerow(r) for r in rows]
        torch.save({"Qs":P.export_Qs(ad),"rank":RANK,"mode":mode,"seed":seed}, f"{CK}/p1_{mode}_s{seed}.pt")
        finals.append(rows[-1][1]); conds.append(rows[-1][2]); s2t.append(hit if hit is not None else STEPS)
        print(f"[{mode} s{seed}] final loss {rows[-1][1]:.4f} cond(B) {rows[-1][2]:.2f} σmin {rows[-1][3]:.4f} steps2target {s2t[-1]} ({time.time()-t0:.0f}s)",flush=True)
        del unet,ad,ps,opt; torch.cuda.empty_cache()
    import statistics as st
    summary[mode]={"final_loss_mean":round(st.mean(finals),4),"final_loss_std":round(st.pstdev(finals),4),
                   "final_cond_mean":round(st.mean(conds),3),"steps_to_target_mean":round(st.mean(s2t),1)}
    print(f"== {mode}: {summary[mode]}",flush=True)
json.dump(summary, open(f"{OUT}/p1_summary.json","w"), indent=2)
print("P1_DONE",flush=True)
