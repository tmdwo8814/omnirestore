"""Scratch RGB encoder/restorer with frozen, checkpoint-derived prototypes."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


CLASSES = ("haze", "rain", "snow")
OFFICIAL_LABELS = ("clear", "snow", "haze", "rain", "low", "haze_rain",
                   "haze_snow", "low_haze", "low_rain", "low_snow",
                   "low_haze_rain", "low_haze_snow")


def load_prototypes(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    candidates = [checkpoint]
    if isinstance(checkpoint, dict):
        candidates += [checkpoint.get(key) for key in ("state_dict", "model_state_dict")]
    state = next((item for item in candidates if isinstance(item, dict)
                  and ("text_embeddings" in item or "module.text_embeddings" in item)), None)
    if state is None:
        raise ValueError("Prototype checkpoint has no text_embeddings tensor")
    table = state.get("text_embeddings", state.get("module.text_embeddings")).detach().float()
    if table.ndim != 2 or table.shape[1] != 512 or not torch.isfinite(table).all():
        raise ValueError("Expected a finite [classes,512] prototype table")
    names = checkpoint.get("class_names", checkpoint.get("labels"))
    if names is None and table.ndim == 2 and table.shape[0] == len(OFFICIAL_LABELS):
        names = OFFICIAL_LABELS
    if names is None or len(names) != table.shape[0] or len(set(names)) != len(names):
        raise ValueError("Unknown prototype class order; provide a checkpoint with class_names metadata")
    selected = table[[list(names).index(name) for name in CLASSES]]
    if (selected.norm(dim=-1) <= 1e-8).any():
        raise ValueError("A selected prototype is zero")
    return F.normalize(selected, dim=-1)


class RGBEncoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = nn.Sequential(network.conv1, network.bn1, network.relu,
                                      network.maxpool, network.layer1, network.layer2,
                                      network.layer3, network.layer4)
        self.proj = nn.Sequential(nn.Conv2d(512, 1024, 1), nn.ReLU(inplace=True))
        self.final = nn.Linear(1024, 512)

    def forward(self, image):
        return F.normalize(self.final(self.proj(self.backbone(image)).mean((-1, -2))), dim=-1)


class JointRestorer(nn.Module):
    def __init__(self, prototypes, shifted_windows=False, text_fusion=False):
        super().__init__()
        from model.wadt_net_shift import WADNet
        self.encoder = RGBEncoder()
        self.restorer = WADNet(channel=16, embed_dim=512, window_size=8,
                               use_windowed_sa=True, use_shifted_wsa=shifted_windows)
        # RGB-only stays z. The optional trained residual supplies known-weather text.
        self.text_fusion = nn.Linear(1024, 512) if text_fusion else None
        if self.text_fusion is not None:
            nn.init.zeros_(self.text_fusion.weight)
            nn.init.zeros_(self.text_fusion.bias)
        self.register_buffer("prototypes", prototypes.detach().clone())
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    def encode(self, condition):
        return self.encoder((condition - self.mean) / self.std)

    def condition_with_text(self, embedding, labels):
        if self.text_fusion is None:
            raise ValueError("This checkpoint has no trained RGB+text fusion path")
        if labels is None or labels.shape != (embedding.shape[0],):
            raise ValueError("RGB+text requires one weather label per image")
        if labels.dtype != torch.long or (labels < 0).any() or (labels >= len(CLASSES)).any():
            raise ValueError("Weather labels must be long indices into haze/rain/snow")
        text = self.prototypes[labels].to(dtype=embedding.dtype)
        residual = self.text_fusion(torch.cat((embedding, text), dim=-1))
        return F.normalize(embedding + residual, dim=-1)

    def restore(self, image, embedding):
        height, width = image.shape[-2:]
        pad_h, pad_w = (-height) % 8, (-width) % 8
        mode = "reflect" if height > pad_h and width > pad_w else "replicate"
        padded = F.pad(image, (0, pad_w, 0, pad_h), mode=mode)
        # WADNet already normalizes [0,1] to [-1,1] internally.
        output = self.restorer(padded, embedding)[0]
        return output[..., :height, :width]

    def forward(self, image, condition, warmup=False, labels=None):
        embedding = self.encode(condition)
        prediction = None if warmup else self.restore(image, embedding)
        if not warmup and self.text_fusion is not None and labels is not None:
            text_condition = self.condition_with_text(embedding, labels)
            prediction = (prediction, self.restore(image, text_condition))
        return prediction, embedding
