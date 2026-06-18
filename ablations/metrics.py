#!/usr/bin/env python3
"""Metric suite: CLIP-I (image-sim), DINO-I (identity-sensitive), CLIP-T (text-align), presence.
Lazy-loaded singletons. system=GeoPaRa."""
import glob, torch
from PIL import Image
G="/home/ubuntu/shangyu_comfyui/geopara_research"
_clip=_cproc=_dino=_dproc=None
def _lazy():
    global _clip,_cproc,_dino,_dproc
    if _clip is None:
        from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoImageProcessor
        _clip=CLIPModel.from_pretrained(f"{G}/models/clip-b32").to("cuda").eval(); _cproc=CLIPProcessor.from_pretrained(f"{G}/models/clip-b32")
        try:
            _dino=AutoModel.from_pretrained(f"{G}/models/dino-vitb16").to("cuda").eval(); _dproc=AutoImageProcessor.from_pretrained(f"{G}/models/dino-vitb16")
        except Exception as e:
            print("DINO not available:",repr(e)[:80]); _dino=False
@torch.no_grad()
def clip_img_emb(imgs):
    _lazy(); px=_cproc(images=imgs,return_tensors="pt").to("cuda"); f=_clip.get_image_features(**px); return f/f.norm(dim=-1,keepdim=True)
@torch.no_grad()
def clip_txt_emb(texts):
    _lazy(); tk=_cproc(text=texts,return_tensors="pt",padding=True).to("cuda"); f=_clip.get_text_features(**tk); return f/f.norm(dim=-1,keepdim=True)
@torch.no_grad()
def dino_emb(imgs):
    _lazy()
    if _dino is False: return None
    px=_dproc(images=imgs,return_tensors="pt").to("cuda"); out=_dino(**px); f=out.last_hidden_state[:,0]; return f/f.norm(dim=-1,keepdim=True)
def load_folder(folder):
    fs=sorted(glob.glob(f"{folder}/*.jpg")+glob.glob(f"{folder}/*.png")+glob.glob(f"{folder}/*.jpeg")); return [Image.open(f).convert("RGB") for f in fs]
def clip_i(gen_imgs, ref_imgs):
    return (clip_img_emb(gen_imgs)@clip_img_emb(ref_imgs).mean(0,keepdim=True).t()).mean().item()
def dino_i(gen_imgs, ref_imgs):
    g=dino_emb(gen_imgs); r=dino_emb(ref_imgs)
    if g is None: return None
    return (g@r.mean(0,keepdim=True).t()).mean().item()
def clip_t(gen_imgs, text):
    return (clip_img_emb(gen_imgs)@clip_txt_emb([text]).t()).mean().item()
def presence(gen_img, object_text, neg_text="a plain background"):
    """soft 'is the object present': CLIP sim to object_text vs neg_text -> [0,1] softmax."""
    ie=clip_img_emb([gen_img]); te=clip_txt_emb([object_text,neg_text])
    s=(ie@te.t())[0]*100; import torch as _t; return _t.softmax(s,0)[0].item()
