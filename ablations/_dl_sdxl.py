import os
os.environ["HF_HOME"]="/home/ubuntu/shangyu_comfyui/hf_cache"
from huggingface_hub import snapshot_download
# SDXL base 1.0 — fp16 weights only (skip non-fp16 dupes, onnx, etc.)
p=snapshot_download("stabilityai/stable-diffusion-xl-base-1.0",
    allow_patterns=["*.json","*.txt","**/*fp16*.safetensors","vae/*.safetensors","*/tokenizer*","*/merges.txt","*/vocab.json","*/special_tokens*"],
    ignore_patterns=["*.onnx","*onnx*","*.bin","*non_ema*","*.ckpt","*0.9*"])
print("SDXL at:",p)
