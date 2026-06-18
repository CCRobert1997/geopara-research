#!/usr/bin/env python3
"""PHASE8 §Y — data efficiency: train the dog concept (rank 8) with n∈{2,3,5} reference images and measure
fidelity. Shows how much data reductive PaRa needs. MEASURED. system=GeoPaRa."""
import sys, os, glob, json, torch, torch.nn.functional as F
from PIL import Image; import torchvision.transforms as T
from diffusers import StableDiffusionPipeline, DDPMScheduler, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; dev="cuda"; R=8
PROMPT="a photo of sks dog"; DDIR="data/dog"
def load_imgs(n,s=512):
    tf=T.Compose([T.Resize(s),T.CenterCrop(s),T.ToTensor(),T.Normalize([0.5]*3,[0.5]*3)])
    fs=sorted(glob.glob(f"{G}/{DDIR}/*.jpg")+glob.glob(f"{G}/{DDIR}/*.png"))[:n]
    return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16")
    vae,te,tok=pipe.vae.to(dev),pipe.text_encoder.to(dev),pipe.tokenizer
    for m in (vae,te): m.requires_grad_(False); m.eval()
    sched=DDPMScheduler.from_config(pipe.scheduler.config); refs=M.load_folder(f"{G}/{DDIR}")
    ids=tok(PROMPT,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(dev)
    with torch.no_grad(): emb=te(ids)[0]
    out=[]
    for n in [2,3,5]:
        imgs=load_imgs(n).to(dev)
        torch.manual_seed(0)
        unet=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").unet.to(dev)
        unet.requires_grad_(False); unet.eval()
        ad=P.inject(unet,R,mode="vanilla"); ps=P.adapter_params(ad); opt=torch.optim.Adam(ps,lr=1e-4)
        for step in range(800):
            x=imgs[torch.randint(0,imgs.shape[0],(1,)).item()][None]
            with torch.no_grad(): lat=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
            noise=torch.randn_like(lat); ts=torch.randint(0,1000,(1,),device=dev).long()
            pred=unet(sched.add_noise(lat,noise,ts),ts,encoder_hidden_states=emb).sample
            loss=F.mse_loss(pred,noise); opt.zero_grad(); loss.backward(); opt.step()
        pipe.unet=unet; pipe.scheduler=DPMSolverMultistepScheduler.from_config(sched.config,algorithm_type="dpmsolver++",use_karras_sigmas=True)
        sm=[pipe(PROMPT,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.0,generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in range(3)]
        ci=round(M.clip_i(sm,refs),3); di=round(M.dino_i(sm,refs) or 0,3)
        out.append({"n_images":n,"clip_i":ci,"dino_i":di,"loss":round(loss.item(),4)})
        print(f"  n={n}: CLIP-I={ci} DINO-I={di}",flush=True)
        del unet,ad,ps,opt; torch.cuda.empty_cache()
    json.dump(out,open(f"{G}/results/ref_count_ablation.json","w"),indent=2); print("REF_COUNT_DONE")
if __name__=="__main__": main()
