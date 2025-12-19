import torch
from diffusers import AutoPipelineForInpainting
from diffusers.models import IPAdapter
from diffusers.utils import load_image
from safetensors.torch import load_file

DEVICE = "cuda"
DTYPE = torch.float16

pipe = AutoPipelineForInpainting.from_pretrained(
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    torch_dtype=DTYPE,
    variant="fp16"
).to(DEVICE)

ip_adapter = IPAdapter(
    pipe.unet,
    image_encoder_path="models/ip-adapter/image_encoder"
).to(DEVICE)

ip_adapter.load_state_dict(load_file("models/output/tryon-ipadapter.safetensors"))

person = load_image("test/person.png").resize((1024,1024))
cloth = load_image("test/cloth.png").resize((1024,1024))
mask = load_image("test/mask.png").resize((1024,1024))

out = pipe(
    prompt="a realistic photo of a person wearing the garment",
    image=person,
    mask_image=mask,
    ip_adapter_image=cloth,
    guidance_scale=7.5,
    num_inference_steps=30,
    strength=0.95
).images[0]

out.save("result.png")
