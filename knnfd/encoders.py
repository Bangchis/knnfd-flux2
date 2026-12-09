"""Frozen feature encoders. Each takes images in [-1, 1] (B,3,H,W) and returns (B,d).
Add an encoder by writing a small class and registering it in ENCODERS."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Base(nn.Module):
    size, mean, std = 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

    def prep(self, x):
        x = F.interpolate((x.float() + 1) / 2, size=(self.size, self.size), mode="bilinear", antialias=True)
        mean = torch.tensor(self.mean, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std


class SigLIP(_Base):
    def __init__(self, name="google/siglip2-base-patch16-224"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.model, self.tok = AutoModel.from_pretrained(name), AutoTokenizer.from_pretrained(name)

    def forward(self, x):
        return self.model.get_image_features(pixel_values=self.prep(x))

    @torch.no_grad()
    def text(self, prompts):
        t = self.tok(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        return self.model.get_text_features(**{k: v.to(self.model.device) for k, v in t.items()})


class MAE(_Base):
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, name="facebook/vit-mae-base"):
        super().__init__()
        from transformers import ViTMAEModel
        self.model = ViTMAEModel.from_pretrained(name, mask_ratio=0.0)

    def forward(self, x):
        return self.model(pixel_values=self.prep(x)).last_hidden_state[:, 1:].mean(1)


class DINOv2(_Base):
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, name="facebook/dinov2-base"):
        super().__init__()
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(name)

    def forward(self, x):
        return self.model(pixel_values=self.prep(x)).last_hidden_state[:, 0]


ENCODERS = {"siglip": SigLIP, "mae": MAE, "dinov2": DINOv2}


def load_encoders(names, device):
    encs = {n: ENCODERS[n]().to(device).eval().requires_grad_(False) for n in names}
    return encs


def encode(encs, x):
    return {n: e(x) for n, e in encs.items()}
