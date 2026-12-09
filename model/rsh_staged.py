"""Separated encoder adaptation and linear-conditioned restoration (RSH v3)."""

import torch
from torch import nn
from torch.nn import functional as F

from model.rsh_joint import CLASSES, RGBEncoder


class AdaptedEmbedder(nn.Module):
    def __init__(self, clip_features, pretrained=False):
        super().__init__()
        if clip_features.shape != (len(CLASSES), 512) or not torch.isfinite(clip_features).all():
            raise ValueError("Expected finite CLIP text features with shape [3,512]")
        if (clip_features.norm(dim=-1) < 1e-8).any():
            raise ValueError("CLIP text features must be nonzero")
        self.rgb = RGBEncoder(pretrained=pretrained)
        self.register_buffer("base_text_features", F.normalize(clip_features.detach().float(), dim=-1))
        # One trainable residual embedding per weather; CLIP itself remains frozen/offline.
        self.text_delta = nn.Parameter(torch.zeros_like(self.base_text_features))
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    def text_prototypes(self):
        return F.normalize(self.base_text_features + self.text_delta, dim=-1)

    def encode(self, rgb_01):
        return self.rgb((rgb_01 - self.mean) / self.std)

    def forward(self, rgb_01):
        return self.encode(rgb_01), self.text_prototypes()


class StagedRestorer(nn.Module):
    def __init__(self, embedder, shifted_windows=False, rgb_only_condition="zero"):
        super().__init__()
        from model.wadt_net_shift import WADNet
        if rgb_only_condition not in ("zero", "predicted"):
            raise ValueError("RGB-only condition must be zero or predicted")
        self.embedder = embedder
        self.embedder.requires_grad_(False)
        self.embedder.eval()
        self.rgb_only_condition = rgb_only_condition
        self.restorer = WADNet(channel=16, embed_dim=512, window_size=8,
                               use_windowed_sa=True, use_shifted_wsa=shifted_windows)
        # Ordinary learned Linear([T,z]); no residual addition or output normalization.
        self.text_fusion = nn.Linear(1024, 512)

    @property
    def prototypes(self):
        return self.embedder.text_prototypes()

    def train(self, mode=True):
        super().train(mode)
        # Frozen weights AND frozen BN statistics throughout restoration training.
        self.embedder.eval()
        return self

    @torch.no_grad()
    def encode(self, condition):
        return self.embedder.encode(condition)

    def condition_without_text(self, embedding):
        if self.rgb_only_condition == "predicted":
            labels = (embedding.float() @ self.prototypes.float().T).argmax(-1)
            text = self.prototypes[labels].to(embedding.dtype)
        else:
            text = torch.zeros_like(embedding)
        return self.text_fusion(torch.cat((text, embedding), dim=-1))

    def condition_with_text(self, embedding, labels):
        if labels is None or labels.shape != (embedding.shape[0],):
            raise ValueError("RGB+text requires one known weather label per image")
        if labels.dtype != torch.long or (labels < 0).any() or (labels >= len(CLASSES)).any():
            raise ValueError("Invalid weather labels")
        text = self.prototypes[labels].to(embedding.dtype)
        return self.text_fusion(torch.cat((text, embedding), dim=-1))

    def restore(self, image, embedding):
        height, width = image.shape[-2:]
        pad_h, pad_w = (-height) % 8, (-width) % 8
        mode = "reflect" if height > pad_h and width > pad_w else "replicate"
        image = F.pad(image, (0, pad_w, 0, pad_h), mode=mode)
        return self.restorer(image, embedding)[0][..., :height, :width]

    def forward(self, image, condition, labels=None):
        embedding = self.encode(condition)
        rgb = self.restore(image, self.condition_without_text(embedding))
        if labels is None:
            return rgb
        text = self.restore(image, self.condition_with_text(embedding, labels))
        return (rgb, text)
