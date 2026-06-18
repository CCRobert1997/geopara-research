from huggingface_hub import snapshot_download
p = snapshot_download(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    local_dir="/home/ubuntu/shangyu_comfyui/geopara_research/models/sd15",
    allow_patterns=["**/*.json","**/*.txt","tokenizer/**","scheduler/**",
                    "vae/*fp16*.safetensors","unet/*fp16*.safetensors","text_encoder/*fp16*.safetensors"],
)
print("downloaded to", p)
