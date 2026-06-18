#!/usr/bin/env python3
"""E1 — train reductive PaRa adapters on SDXL 1.0 (DreamBooth). Ports the SD1.5 reductive adapter
(para_sd15.PaRaLinear/inject, dim-agnostic) to SDXL's dual-text-encoder + add_time_ids pipeline.
MEASURED. system=GeoPaRa. Saves ckpts/{concept}_sdxl_r{R}.pt (same {Qs,rank,cls} schema as SD1.5).

Usage: train_sdxl.py <rank> [steps] [size]   (default rank from arg, steps=800, size=768)
"""
import os, sys, glob, json, time, math
os.environ.setdefault("HF_HOME", "/home/ubuntu/shangyu_comfyui/hf_cache")
import torch, torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler
from transformers import CLIPTextModel, CLIPTextModelWithProjection, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P
G = "/home/ubuntu/shangyu_comfyui/geopara_research"; SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
dev = "cuda"
CONC = {  # concept -> (instance prompt, data dir)
 "dog":        ("a photo of sks dog",        "data/dog"),
 "sunglasses": ("a photo of sks sunglasses", "data/pink_sunglasses"),
 "teapot":     ("a photo of sks teapot",     "data/teapot"),
 "backpack":   ("a photo of sks backpack",   "data/backpack"),
 "watercolor": ("an artwork in sks style",   "data/style_watercolor"),
 "sketch":     ("an artwork in sks style",   "data/style_sketch"),
}

def load_imgs(d, s):
    tf = T.Compose([T.Resize(s), T.CenterCrop(s), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])
    fs = sorted(glob.glob(f"{G}/{d}/*.jpg") + glob.glob(f"{G}/{d}/*.png"))
    return torch.stack([tf(Image.open(f).convert("RGB")) for f in fs])

@torch.no_grad()
def encode_prompt(prompt, toks, encs):
    embs = []
    pooled = None
    for tok, enc in zip(toks, encs):
        ids = tok(prompt, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(dev)
        out = enc(ids, output_hidden_states=True)
        pooled = out[0]                    # last encoder (proj) gives pooled text_embeds
        embs.append(out.hidden_states[-2]) # penultimate hidden state (SDXL convention)
    return torch.cat(embs, dim=-1), pooled  # (1,77,2048), (1,1280)

def main():
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 768
    t0 = time.time()
    tok1 = AutoTokenizer.from_pretrained(SDXL, subfolder="tokenizer")
    tok2 = AutoTokenizer.from_pretrained(SDXL, subfolder="tokenizer_2")
    enc1 = CLIPTextModel.from_pretrained(SDXL, subfolder="text_encoder", torch_dtype=torch.float16, variant="fp16").to(dev).eval()
    enc2 = CLIPTextModelWithProjection.from_pretrained(SDXL, subfolder="text_encoder_2", torch_dtype=torch.float16, variant="fp16").to(dev).eval()
    vae = AutoencoderKL.from_pretrained(SDXL, subfolder="vae").to(dev, torch.float32).eval()  # fp32 (fp16 VAE NaNs)
    sched = DDPMScheduler.from_pretrained(SDXL, subfolder="scheduler")
    # precompute per-concept prompt embeds (fp32) + latents, then free text encoders
    pre = {}
    for name, (prompt, ddir) in CONC.items():
        pe, pl = encode_prompt(prompt, [tok1, tok2], [enc1, enc2])
        imgs = load_imgs(ddir, SIZE).to(dev, torch.float32)
        with torch.no_grad():
            lat = vae.encode(imgs).latent_dist.sample() * vae.config.scaling_factor   # (N,4,h,w) fp32
        pre[name] = (pe.float(), pl.float(), lat)
        print(f"[pre] {name}: lat {tuple(lat.shape)}", flush=True)
    del enc1, enc2; torch.cuda.empty_cache()
    add_time = torch.tensor([[SIZE, SIZE, 0, 0, SIZE, SIZE]], dtype=torch.float32, device=dev)

    for name, (prompt, ddir) in CONC.items():
        pe, pl, lat = pre[name]
        unet = UNet2DConditionModel.from_pretrained(SDXL, subfolder="unet", torch_dtype=torch.float16, variant="fp16").to(dev, torch.float32)
        unet.requires_grad_(False); unet.eval()
        ad = P.inject(unet, R, mode="vanilla"); ps = P.adapter_params(ad)
        opt = torch.optim.Adam(ps, lr=1e-4)
        last = []
        for step in range(STEPS):
            i = torch.randint(0, lat.shape[0], (1,)).item()
            x = lat[i:i+1]
            noise = torch.randn_like(x)
            t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev).long()
            noisy = sched.add_noise(x, noise, t)
            pred = unet(noisy, t, encoder_hidden_states=pe,
                        added_cond_kwargs={"text_embeds": pl, "time_ids": add_time}).sample
            loss = F.mse_loss(pred, noise)
            opt.zero_grad(); loss.backward(); opt.step(); last.append(loss.item())
        Qs = P.export_Qs(ad)
        cls = name if not name.endswith("water") else name
        torch.save({"Qs": Qs, "rank": R, "cls": name, "backbone": "sdxl", "size": SIZE,
                    "loss50": round(sum(last[-50:])/50, 4)}, f"{G}/ckpts/{name}_sdxl_r{R}.pt")
        print(f"[train] {name} r{R}: loss(50)={sum(last[-50:])/50:.4f}  {len(Qs)} layers  {int(time.time()-t0)}s", flush=True)
        del unet, ad, ps, opt; torch.cuda.empty_cache()
    print("SDXL_TRAIN_DONE")

if __name__ == "__main__":
    main()
