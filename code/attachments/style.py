import numpy as np
import torch
import cv2
from functools import partial


class FourierStyle:
    def __init__(self, images, beta=0.05, p=0.5):
        self.images, self.beta, self.p = images, beta, p

    def __call__(self, image, mask=None, masks=None, **_):
        keep = {"mask": mask} if masks is None else {"masks": masks} # pass the mask(s) through untouched
        if np.random.random() > self.p:
            return {"image": image, **keep}
        
        other = self.images[np.random.randint(len(self.images))]
        rgb = image[..., :3].astype(np.float32)
        ref = other[..., :3].astype(np.float32)
        
        # if the reference image is a different size, resize it to match the input image
        if ref.shape != rgb.shape:
            ref = cv2.resize(ref, (rgb.shape[1], rgb.shape[0]))

        # colors get adjusted by swapping low-frequency
        f_img = np.fft.fftshift(np.fft.fft2(rgb, axes=(0, 1)), axes=(0, 1))
        f_ref = np.fft.fftshift(np.fft.fft2(ref, axes=(0, 1)), axes=(0, 1))
        amp, phase = np.abs(f_img), np.angle(f_img)
        H, W = rgb.shape[:2]
        b = max(1, int(min(H, W) * self.beta * np.random.uniform(0.5, 1.0))) # size of the swapped low-frequency box
        cy, cx = H // 2, W // 2
        amp[cy - b:cy + b, cx - b:cx + b] = np.abs(f_ref)[cy - b:cy + b, cx - b:cx + b]
        out = np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * phase), axes=(0, 1)), axes=(0, 1)).real

        # clip and convert back to uint8
        image = image.copy()
        image[..., :3] = np.clip(out, 0, 255).astype(np.uint8)
        return {"image": image, **keep}


def mixstyle_hook(module, inputs, out, p, beta):
    # only while training between smaples
    if not module.training or out.size(0) < 2 or torch.rand(1).item() > p:
        return out

    # mix each sample's feature mean/std with a random other sample in the batch
    B = out.size(0)
    mu = out.mean(dim=(2, 3), keepdim=True).detach()
    sig = (out.var(dim=(2, 3), keepdim=True) + 1e-6).sqrt().detach()
    lam = beta.sample((B, 1, 1, 1)).to(out.device, out.dtype)
    perm = torch.randperm(B, device=out.device)
    mu_mix = lam * mu + (1 - lam) * mu[perm]
    sig_mix = lam * sig + (1 - lam) * sig[perm]
    return (out - mu) / sig * sig_mix + mu_mix


def add_mixstyle(unet, p=0.5, alpha=0.1, layers=("layer1", "layer2", "layer3")):
    # attach MixStyle to the encoder blocks in training
    hook = partial(mixstyle_hook, p=p, beta=torch.distributions.Beta(alpha, alpha))
    for name in layers:
        getattr(unet.encoder, name).register_forward_hook(hook)
