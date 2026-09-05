import numpy as np
import torch
from diffusers import AutoencoderTiny
from PIL import Image


def main() -> None:
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd3")
    vae.eval()
    vae.requires_grad_(False)

    # create a gradient image
    img = np.zeros((1024, 1024, 3), dtype=np.float32)
    for i in range(1024):
        for j in range(1024):
            img[i, j, 0] = i / 1024.0
            img[i, j, 1] = j / 1024.0
            img[i, j, 2] = 0.5

    # Convert to [-1, 1]
    img_tensor = torch.tensor(img).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0

    with torch.no_grad():
        latents = vae.encode(img_tensor).latents
        out = vae.decode(latents).sample

    out_img = ((out[0].permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(out_img).save("test_reconstruct.png")
    print("Reconstruction done")


if __name__ == "__main__":
    main()
