#!/usr/bin/env python3
"""E2 — ZipLoRA (mkshing/ziplora-pytorch) faithful reimpl on diffusers 0.31 (their trainer is pre-PEFT, won't
run on our pinned env). Per-layer per-input-channel mergers m1,m2: merged delta = m1⊙W1 + m2⊙W2 (W1=content
LoRA delta, W2=style LoRA delta). Trained to match the merged model's epsilon to the content-only model on
content prompts and the style-only model on style prompts + λ·|m1·m2| disjointness (their loss). Content+style
tasks only (ZipLoRA's home turf). Renders + scores. MEASURED; labeled as our faithful reimpl.
Usage: ziplora_merge.py <rank> [steps]  -> results/e2_ziplora.json + samples/e2_ziplora_*.png
"""
import os, sys, glob, json, time, statistics
os.environ.setdefault("HF_HOME", "/home/ubuntu/shangyu_comfyui/hf_cache")
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from transformers import CLIPTextModel, CLIPTextModelWithProjection, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SDXL="stabilityai/stable-diffusion-xl-base-1.0"; dev="cuda"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; SIZE=768; LAM=0.01
# (content, style, compose prompt, content prompt, style prompt, content dir, style dir, content-obj, style-obj)
PAIRS=[("dog","watercolor","a sks dog in sks watercolor style","a photo of sks dog","an artwork in sks style",
        "data/dog","data/style_watercolor","a dog","a watercolor painting"),
       ("teapot","sketch","a sks teapot in sks pencil sketch style","a photo of sks teapot","an artwork in sks style",
        "data/teapot","data/style_sketch","a teapot","a pencil sketch")]
TARGET=("to_q","to_k","to_v","to_out.0")
class ZipMerge(nn.Module):
    def __init__(self, base, W1, W2):
        super().__init__(); self.weight=base.weight; self.bias=base.bias
        self.weight.requires_grad_(False)
        self.register_buffer("W1", W1.to(base.weight.device,torch.float16))   # fp16 to halve GPU mem
        self.register_buffer("W2", W2.to(base.weight.device,torch.float16))
        self.m1=nn.Parameter(torch.ones(base.in_features,device=base.weight.device))  # fp32 params (Adam)
        self.m2=nn.Parameter(torch.ones(base.in_features,device=base.weight.device)); self.mode="merge"
    def _mw(self): return self.m1.half()[None,:]*self.W1+self.m2.half()[None,:]*self.W2
    def forward(self,x):
        b=F.linear(x,self.weight,self.bias)
        if self.mode=="w1": d=F.linear(x,self.W1)
        elif self.mode=="w2": d=F.linear(x,self.W2)
        else: d=F.linear(x,self._mw())
        return b+d
    def merged(self): return self._mw().detach().float().cpu()
    def disj(self): return (self.m1*self.m2).abs().mean()
def load_imgs(d,s):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{G}/{d}/*.jpg")+glob.glob(f"{G}/{d}/*.png")); return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
@torch.no_grad()
def enc(p,toks,encs):
    embs=[];pl=None
    for tok,e in zip(toks,encs):
        ids=tok(p,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
        o=e(ids,output_hidden_states=True); pl=o[0]; embs.append(o.hidden_states[-2])
    return torch.cat(embs,dim=-1),pl   # fp16 (match fp16 unet)
def main():
    R=int(sys.argv[1]) if len(sys.argv)>1 else 8; STEPS=int(sys.argv[2]) if len(sys.argv)>2 else 250
    tok1=AutoTokenizer.from_pretrained(SDXL,subfolder="tokenizer"); tok2=AutoTokenizer.from_pretrained(SDXL,subfolder="tokenizer_2")
    e1=CLIPTextModel.from_pretrained(SDXL,subfolder="text_encoder",torch_dtype=torch.float16,variant="fp16").to(dev).eval()
    e2=CLIPTextModelWithProjection.from_pretrained(SDXL,subfolder="text_encoder_2",torch_dtype=torch.float16,variant="fp16").to(dev).eval()
    vae=AutoencoderKL.from_pretrained(SDXL,subfolder="vae").to(dev,torch.float32).eval(); sched=DDPMScheduler.from_pretrained(SDXL,subfolder="scheduler")
    addt=torch.tensor([[SIZE,SIZE,0,0,SIZE,SIZE]],dtype=torch.float16,device=dev)
    merged_store={}  # pair -> {layer: merged_delta}
    unet=UNet2DConditionModel.from_pretrained(SDXL,subfolder="unet",torch_dtype=torch.float16,variant="fp16").to(dev); unet.requires_grad_(False)  # fp16
    base_lin={n:m for n,m in unet.named_modules() if isinstance(m,nn.Linear) and n.endswith(TARGET)}
    for (c,s,cp,cprompt,sprompt,cdir,sdir,*_ ) in PAIRS:
        DLc=torch.load(f"{G}/ckpts/{c}_sdxllora_r{R}.pt",map_location="cpu")["deltas"]
        DLs=torch.load(f"{G}/ckpts/{s}_sdxllora_r{R}.pt",map_location="cpu")["deltas"]
        # inject ZipMerge
        mods={}
        for n,base in base_lin.items():
            par=unet.get_submodule(n.rsplit(".",1)[0]); attr=n.rsplit(".",1)[1]
            zm=ZipMerge(base,DLc[n],DLs[n]); setattr(par,attr,zm); mods[n]=zm
        pe_c,pl_c=enc(cprompt,[tok1,tok2],[e1,e2]); pe_s,pl_s=enc(sprompt,[tok1,tok2],[e1,e2])
        with torch.no_grad():
            lat_c=(vae.encode(load_imgs(cdir,SIZE).to(dev,torch.float32)).latent_dist.sample()*vae.config.scaling_factor).half()
            lat_s=(vae.encode(load_imgs(sdir,SIZE).to(dev,torch.float32)).latent_dist.sample()*vae.config.scaling_factor).half()
        opt=torch.optim.Adam([p for m in mods.values() for p in (m.m1,m.m2)],lr=1e-3); t0=time.time()
        def setmode(md):
            for m in mods.values(): m.mode=md
        for step in range(STEPS):
            tot=0.0
            for (lat,pe,pl) in [(lat_c,pe_c,pl_c),(lat_s,pe,pl) if False else (lat_s,pe_s,pl_s)]:
                i=torch.randint(0,lat.shape[0],(1,)).item(); x=lat[i:i+1]; noise=torch.randn_like(x); t=torch.randint(0,1000,(1,),device=dev).long(); noisy=sched.add_noise(x,noise,t)
                setmode("w1" if pe is pe_c else "w2")
                with torch.no_grad(): tgt=unet(noisy,t,encoder_hidden_states=pe,added_cond_kwargs={"text_embeds":pl,"time_ids":addt}).sample
                setmode("merge")
                pred=unet(noisy,t,encoder_hidden_states=pe,added_cond_kwargs={"text_embeds":pl,"time_ids":addt}).sample
                tot=tot+F.mse_loss(pred,tgt)
            disj=LAM*sum(m.disj() for m in mods.values())/len(mods)
            loss=tot+disj; opt.zero_grad(); loss.backward(); opt.step()
        merged_store[(c,s)]={n:m.merged() for n,m in mods.items()}
        print(f"[ziplora] {c}+{s}: merger trained {STEPS} steps, final loss {float(loss):.4f}  {int(time.time()-t0)}s",flush=True)
        # restore base linears for next pair
        for n,base in base_lin.items():
            par=unet.get_submodule(n.rsplit(".",1)[0]); attr=n.rsplit(".",1)[1]; setattr(par,attr,base)
    del unet,e1,e2; torch.cuda.empty_cache()
    # render + score with merged deltas (weight-mod on pipe)
    pipe=StableDiffusionXLPipeline.from_pretrained(SDXL,torch_dtype=torch.float16,variant="fp16",use_safetensors=True).to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True); pipe.set_progress_bar_config(disable=True)
    tgt={n:m for n,m in pipe.unet.named_modules() if isinstance(m,nn.Linear) and n.endswith(TARGET)}
    W0={n:m.weight.data.float().cpu().clone() for n,m in tgt.items()}
    out=[]
    for (c,s,cp,cprompt,sprompt,cdir,sdir,cobj,sobj) in PAIRS:
        md=merged_store[(c,s)]
        for n in tgt: tgt[n].weight.data=(W0[n]+md[n].float()).to(tgt[n].weight.device,tgt[n].weight.dtype)
        ims=[pipe(cp,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,height=SIZE,width=SIZE,generator=torch.Generator("cuda").manual_seed(k)).images[0] for k in range(1,9)]
        for n in tgt: tgt[n].weight.data=W0[n].to(tgt[n].weight.device,tgt[n].weight.dtype)
        rc=M.load_folder(f"{G}/{cdir}"); rs=M.load_folder(f"{G}/{sdir}")
        ap=sum(1 for im in ims if M.presence(im,cobj)>0.5 and M.presence(im,sobj)>0.5)/len(ims)
        ci_c=round(M.clip_i(ims,rc),3); ci_s=round(M.clip_i(ims,rs),3); di_c=round(M.dino_i(ims,rc) or 0,3)
        out.append({"concepts":[c,s],"method":"ziplora_reimpl","all_present":round(ap,3),
                    "worst_clip_i":round(min(ci_c,ci_s),3),"content_clip_i":ci_c,"style_clip_i":ci_s,"content_dino_i":di_c})
        ims[0].save(f"{G}/samples/e2_ziplora_{c}_{s}.png")
        print(f"  [ziplora] {c}+{s}: all-present={ap:.3f} worstCLIP={min(ci_c,ci_s):.3f} (content {ci_c}/style {ci_s})",flush=True)
    json.dump(out,open(f"{G}/results/e2_ziplora.json","w"),indent=2); print("ZIPLORA_DONE")
if __name__=="__main__": main()
