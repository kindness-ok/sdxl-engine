import os
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from diffusers import (
    AutoPipelineForInpainting,
    DDPMScheduler
)
from diffusers.models import IPAdapter
from safetensors.torch import save_file
from tqdm import tqdm

# ---------------------------
# Config
# ---------------------------
DEVICE = "cuda"
DTYPE = torch.float16
EPOCHS = 30
LR = 1e-4
SAVE_EVERY = 5

BASE_MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
OUTPUT_DIR = "models/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# Dataset
# ---------------------------
class TryOnDataset(Dataset):
    def __init__(self, root):
        self.samples = [os.path.join(root, s) for s in os.listdir(root)]
        self.img_t = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        self.mask_t = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p = self.samples[idx]

        person = self.img_t(Image.open(f"{p}/person.png").convert("RGB"))
        cloth = self.img_t(Image.open(f"{p}/cloth.png").convert("RGB"))
        mask = self.mask_t(Image.open(f"{p}/mask.png").convert("L"))

        prompt = (
            open(f"{p}/caption.txt").read().strip()
            if os.path.exists(f"{p}/caption.txt")
            else "a realistic photo of a person wearing the garment"
        )

        return person, cloth, mask, prompt

# ---------------------------
# Load pipeline
# ---------------------------
pipe = AutoPipelineForInpainting.from_pretrained(
    BASE_MODEL,
    torch_dtype=DTYPE,
    variant="fp16"
).to(DEVICE)

pipe.unet.requires_grad_(False)
pipe.vae.requires_grad_(False)
pipe.text_encoder.requires_grad_(False)
pipe.text_encoder_2.requires_grad_(False)

scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

# ---------------------------
# IP-Adapter
# ---------------------------
ip_adapter = IPAdapter(
    pipe.unet,
    image_encoder_path="models/ip-adapter/image_encoder",
    ip_ckpt="models/ip-adapter/ip-adapter_sdxl.bin"
).to(DEVICE)

optimizer = torch.optim.AdamW(ip_adapter.parameters(), lr=LR)

# ---------------------------
# Data
# ---------------------------
dataset = TryOnDataset("data/train")
loader = DataLoader(dataset, batch_size=1, shuffle=True)

# ---------------------------
# Training
# ---------------------------
pipe.train()
ip_adapter.train()

for epoch in range(EPOCHS):
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for person, cloth, mask, prompt in pbar:
        optimizer.zero_grad()

        person = person.to(DEVICE, DTYPE)
        cloth = cloth.to(DEVICE, DTYPE)

        # Encode person image → latent
        latents = pipe.vae.encode(person).latent_dist.sample()
        latents = latents * pipe.vae.config.scaling_factor

        # Sample noise
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, scheduler.num_train_timesteps,
            (1,), device=DEVICE
        ).long()

        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

        # Text embeddings
        prompt_embeds, pooled = pipe.encode_prompt(prompt, DEVICE)

        # Predict noise
        noise_pred = pipe.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs={"text_embeds": pooled},
            ip_adapter_image=cloth
        ).sample

        loss = F.mse_loss(noise_pred, noise)
        loss.backward()
        optimizer.step()

        pbar.set_postfix(loss=loss.item())

    # Save checkpoint
    if epoch % SAVE_EVERY == 0:
        save_file(
            {k: v.cpu() for k, v in ip_adapter.state_dict().items()},
            f"{OUTPUT_DIR}/tryon-ipadapter-epoch{epoch}.safetensors"
        )

# Final save
save_file(
    {k: v.cpu() for k, v in ip_adapter.state_dict().items()},
    f"{OUTPUT_DIR}/tryon-ipadapter-final.safetensors"
)

print("✅ Training complete")
