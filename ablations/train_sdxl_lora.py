#!/usr/bin/env python3
"""E2 — train standard SDXL DreamBooth LoRA adapters (the additive family's native adapter), via PEFT on
diffusers 0.31 (the ZipLoRA repo's own trainer is pre-PEFT and won't run on our pinned env). Same concepts
/ data / DreamBooth prompts as the reductive E1 adapters → fair same-backbone comparison. Saves the per-
layer LoRA delta-W (B@A) so the merges (naive-sum / ZipLoRA / Orthogonal-Adaptation) can be applied uniformly.
MEASURED. Usage: train_sdxl_lora.py <rank> [steps] [size]   Saves ckpts/{concept}_sdxllora_r{R}.pt
"""
import os, sys, glob, time
os.environ.setdefault("HF_HOME", "/home/ubuntu/shangyu_comfyui/hf_cache")
import torch, torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler
from transformers import CLIPTextModel, CLIPTextModelWithProjection, AutoTokenizer
from peft import LoraConfig, get_peft_model_state_dict
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SDXL="stabilityai/stable-diffusion-xl-base-1.0"; dev="cuda"
CONC={"dog":("a photo of sks dog","data/dog"),"sunglasses":("a photo of sks sunglasses","data/pink_sunglasses"),
      "teapot":("a photo of sks teapot","data/teapot"),"backpack":("a photo of sks backpack","data/backpack"),
      "watercolor":("an artwork in sks style","data/style_watercolor"),"sketch":("an artwork in sks style","data/style_sketch")}
TARGET=["to_q","to_k","to_v","to_out.0"]
def load_imgs(d,s):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{G}/{d}/*.jpg")+glob.glob(f"{G}/{d}/*.png")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
@torch.no_grad()
def enc_prompt(prompt,toks,encs):
    embs=[];pl=None
    for tok,enc in zip(toks,encs):
        ids=tok(prompt,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
        o=enc(ids,output_hidden_states=True); pl=o[0]; embs.append(o.hidden_states[-2])
    return torch.cat(embs,dim=-1),pl
def main():
    R=int(sys.argv[1]) if len(sys.argv)>1 else 8
    STEPS=int(sys.argv[2]) if len(sys.argv)>2 else 800
    SIZE=int(sys.argv[3]) if len(sys.argv)>3 else 768
    t0=time.time()
    tok1=AutoTokenizer.from_pretrained(SDXL,subfolder="tokenizer"); tok2=AutoTokenizer.from_pretrained(SDXL,subfolder="tokenizer_2")
    enc1=CLIPTextModel.from_pretrained(SDXL,subfolder="text_encoder",torch_dtype=torch.float16,variant="fp16").to(dev).eval()
    enc2=CLIPTextModelWithProjection.from_pretrained(SDXL,subfolder="text_encoder_2",torch_dtype=torch.float16,variant="fp16").to(dev).eval()
    vae=AutoencoderKL.from_pretrained(SDXL,subfolder="vae").to(dev,torch.float32).eval()
    sched=DDPMScheduler.from_pretrained(SDXL,subfolder="scheduler")
    pre={}
    for n,(p,dd) in CONC.items():
        pe,pl=enc_prompt(p,[tok1,tok2],[enc1,enc2]); imgs=load_imgs(dd,SIZE).to(dev,torch.float32)
        with torch.no_grad(): lat=vae.encode(imgs).latent_dist.sample()*vae.config.scaling_factor
        pre[n]=(pe.float(),pl.float(),lat)
    del enc1,enc2; torch.cuda.empty_cache()
    add_time=torch.tensor([[SIZE,SIZE,0,0,SIZE,SIZE]],dtype=torch.float32,device=dev)
    for n,(p,dd) in CONC.items():
        pe,pl,lat=pre[n]
        unet=UNet2DConditionModel.from_pretrained(SDXL,subfolder="unet",torch_dtype=torch.float16,variant="fp16").to(dev,torch.float32)
        unet.requires_grad_(False)
        unet.add_adapter(LoraConfig(r=R,lora_alpha=R,target_modules=TARGET,init_lora_weights="gaussian"))
        ps=[q for q in unet.parameters() if q.requires_grad]; opt=torch.optim.Adam(ps,lr=1e-4); last=[]
        for step in range(STEPS):
            i=torch.randint(0,lat.shape[0],(1,)).item(); x=lat[i:i+1]; noise=torch.randn_like(x)
            t=torch.randint(0,sched.config.num_train_timesteps,(1,),device=dev).long()
            pred=unet(sched.add_noise(x,noise,t),t,encoder_hidden_states=pe,added_cond_kwargs={"text_embeds":pl,"time_ids":add_time}).sample
            loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step(); last.append(loss.item())
        # extract per-target-layer delta-W = (alpha/r) * B @ A, keyed by base module name
        sd=get_peft_model_state_dict(unet); deltas={}
        bases=sorted({k.rsplit(".lora_A.weight",1)[0] for k in sd if ".lora_A.weight" in k})
        for b in bases:
            A=sd[f"{b}.lora_A.weight"].float(); B=sd[f"{b}.lora_B.weight"].float()
            deltas[b.replace("base_model.model.","")] = (R/R)*(B@A)   # alpha/r = 1
        torch.save({"deltas":deltas,"rank":R,"cls":n,"backbone":"sdxl","size":SIZE,"loss50":round(sum(last[-50:])/50,4)},
                   f"{G}/ckpts/{n}_sdxllora_r{R}.pt")
        print(f"[lora] {n} r{R}: loss(50)={sum(last[-50:])/50:.4f}  {len(deltas)} layers  {int(time.time()-t0)}s",flush=True)
        del unet,ps,opt; torch.cuda.empty_cache()
    print("SDXL_LORA_DONE")
if __name__=="__main__": main()
