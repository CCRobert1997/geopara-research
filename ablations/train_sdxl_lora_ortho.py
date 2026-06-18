#!/usr/bin/env python3
"""E2 — Orthogonal Adaptation (Po et al.) faithful reimpl on SDXL. Each concept's LoRA uses a FROZEN
orthonormal down-projection A; across concepts the A rows are taken from disjoint slices of a per-layer
SHARED orthonormal basis → A_i A_jᵀ = 0 (exact cross-concept orthogonality) → summing the LoRAs is
interference-free (the paper's core). Train B only. Saves dense delta-W (B@A) same schema as the standard
LoRA so the bake-off applies all merges uniformly. MEASURED. system=GeoPaRa.
Usage: train_sdxl_lora_ortho.py <rank> [steps] [size]  -> ckpts/{concept}_sdxlortho_r{R}.pt
"""
import os, sys, glob, time, hashlib
os.environ.setdefault("HF_HOME", "/home/ubuntu/shangyu_comfyui/hf_cache")
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler
from transformers import CLIPTextModel, CLIPTextModelWithProjection, AutoTokenizer
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SDXL="stabilityai/stable-diffusion-xl-base-1.0"; dev="cuda"
CONC=[("dog","a photo of sks dog","data/dog"),("sunglasses","a photo of sks sunglasses","data/pink_sunglasses"),
      ("teapot","a photo of sks teapot","data/teapot"),("backpack","a photo of sks backpack","data/backpack"),
      ("watercolor","an artwork in sks style","data/style_watercolor"),("sketch","an artwork in sks style","data/style_sketch")]
KMAX=len(CONC); TARGET=("to_q","to_k","to_v","to_out.0")
def lseed(name): return int(hashlib.md5(name.encode()).hexdigest()[:8],16)
class OrthoLoRA(nn.Module):
    def __init__(self, base, r, cidx):
        super().__init__(); self.weight=base.weight; self.bias=base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None: self.bias.requires_grad_(False)
        inn=base.in_features; out=base.out_features
        g=torch.Generator().manual_seed(lseed(getattr(base,'_pname',str(inn))))
        O=torch.linalg.qr(torch.randn(inn, KMAX*r, generator=g)).Q.t()   # (KMAX*r, inn) orthonormal rows
        self.A=nn.Parameter(O[cidx*r:(cidx+1)*r,:].contiguous(), requires_grad=False)  # (r, inn)
        self.B=nn.Parameter(torch.zeros(out, r))                          # trained
    def forward(self,x):
        return F.linear(x,self.weight,self.bias)+F.linear(F.linear(x,self.A),self.B)
    def delta(self): return (self.B@self.A).detach().float().cpu()        # (out,inn)
def inject_ortho(unet,r,cidx):
    ad=[]
    for name,mod in list(unet.named_modules()):
        if isinstance(mod,nn.Linear) and name.endswith(TARGET):
            mod._pname=name
            par=unet.get_submodule(name.rsplit(".",1)[0]); attr=name.rsplit(".",1)[1]
            m=OrthoLoRA(mod,r,cidx).to(mod.weight.device); setattr(par,attr,m); ad.append((name,m))
    return ad
def load_imgs(d,s):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{G}/{d}/*.jpg")+glob.glob(f"{G}/{d}/*.png")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
@torch.no_grad()
def enc_prompt(p,toks,encs):
    embs=[];pl=None
    for tok,enc in zip(toks,encs):
        ids=tok(p,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
        o=enc(ids,output_hidden_states=True); pl=o[0]; embs.append(o.hidden_states[-2])
    return torch.cat(embs,dim=-1),pl
def main():
    R=int(sys.argv[1]) if len(sys.argv)>1 else 8; STEPS=int(sys.argv[2]) if len(sys.argv)>2 else 800; SIZE=int(sys.argv[3]) if len(sys.argv)>3 else 768
    t0=time.time()
    tok1=AutoTokenizer.from_pretrained(SDXL,subfolder="tokenizer"); tok2=AutoTokenizer.from_pretrained(SDXL,subfolder="tokenizer_2")
    enc1=CLIPTextModel.from_pretrained(SDXL,subfolder="text_encoder",torch_dtype=torch.float16,variant="fp16").to(dev).eval()
    enc2=CLIPTextModelWithProjection.from_pretrained(SDXL,subfolder="text_encoder_2",torch_dtype=torch.float16,variant="fp16").to(dev).eval()
    vae=AutoencoderKL.from_pretrained(SDXL,subfolder="vae").to(dev,torch.float32).eval(); sched=DDPMScheduler.from_pretrained(SDXL,subfolder="scheduler")
    pre={}
    for n,p,dd in CONC:
        pe,pl=enc_prompt(p,[tok1,tok2],[enc1,enc2]); imgs=load_imgs(dd,SIZE).to(dev,torch.float32)
        with torch.no_grad(): lat=vae.encode(imgs).latent_dist.sample()*vae.config.scaling_factor
        pre[n]=(pe.float(),pl.float(),lat)
    del enc1,enc2; torch.cuda.empty_cache(); add_time=torch.tensor([[SIZE,SIZE,0,0,SIZE,SIZE]],dtype=torch.float32,device=dev)
    for cidx,(n,p,dd) in enumerate(CONC):
        pe,pl,lat=pre[n]
        unet=UNet2DConditionModel.from_pretrained(SDXL,subfolder="unet",torch_dtype=torch.float16,variant="fp16").to(dev,torch.float32)
        unet.requires_grad_(False); ad=inject_ortho(unet,R,cidx); ps=[m.B for _,m in ad]; opt=torch.optim.Adam(ps,lr=1e-4); last=[]
        for step in range(STEPS):
            i=torch.randint(0,lat.shape[0],(1,)).item(); x=lat[i:i+1]; noise=torch.randn_like(x); t=torch.randint(0,sched.config.num_train_timesteps,(1,),device=dev).long()
            pred=unet(sched.add_noise(x,noise,t),t,encoder_hidden_states=pe,added_cond_kwargs={"text_embeds":pl,"time_ids":add_time}).sample
            loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step(); last.append(loss.item())
        deltas={name:m.delta() for name,m in ad}
        torch.save({"deltas":deltas,"rank":R,"cls":n,"cidx":cidx,"backbone":"sdxl","method":"ortho_adapt","size":SIZE,"loss50":round(sum(last[-50:])/50,4)},f"{G}/ckpts/{n}_sdxlortho_r{R}.pt")
        print(f"[ortho] {n} r{R} cidx{cidx}: loss(50)={sum(last[-50:])/50:.4f}  {len(deltas)} layers  {int(time.time()-t0)}s",flush=True)
        del unet,ad,ps,opt; torch.cuda.empty_cache()
    print("SDXL_ORTHO_DONE")
if __name__=="__main__": main()
