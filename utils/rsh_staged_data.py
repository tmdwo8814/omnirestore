"""Stage-1-only weak perturbations; stage 2 uses the unmodified paired loader."""

import random

import numpy as np
from PIL import Image, ImageOps

from utils.rsh_data import CLASSES


PROMPTS = {
    "haze": ("An outdoor photograph degraded by atmospheric haze.",
             "A low contrast image with distant objects obscured by haze.",
             "A scene covered by a gray atmospheric veil.",
             "A hazy photograph with faded colors and reduced visibility."),
    "rain": ("An outdoor photograph degraded by rain streaks.",
             "A rainy image with diagonal streaks across the scene.",
             "A photograph with dense rain obscuring background detail.",
             "An image affected by rain streaks and rain accumulation."),
    "snow": ("An outdoor photograph degraded by falling snow.",
             "A snowy image with bright flakes obscuring the scene.",
             "A photograph containing snow particles of different sizes.",
             "An image affected by dense snowflakes and snow streaks."),
}


def weak_perturb(rgb, noise_std=0.01, brightness=0.03, contrast=0.05, rng=None):
    """Inputs/outputs are RGB [0,1]. Defaults are intentionally weak."""
    if min(noise_std, brightness, contrast) < 0:
        raise ValueError("Perturbation magnitudes must be nonnegative")
    rng = np.random if rng is None else rng
    image = np.array(rgb, dtype=np.float32, copy=True)
    if contrast:
        mean = image.mean(axis=(0, 1), keepdims=True)
        image = (image - mean) * rng.uniform(1 - contrast, 1 + contrast) + mean
    if brightness:
        image = image + rng.uniform(-brightness, brightness)
    if noise_std:
        image = image + rng.normal(0, noise_std, image.shape).astype(np.float32)
    return np.clip(image, 0, 1).astype(np.float32)


class EncoderImages:
    """Only the classification stage uses photometric perturbations."""
    def __init__(self, pairs, train, size=224, noise_std=0.01, brightness=0.03, contrast=0.05):
        self.pairs, self.train, self.size = pairs, train, size
        self.noise_std, self.brightness, self.contrast = noise_std, brightness, contrast

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        with Image.open(pair.image) as source:
            image = source.convert("RGB")
        if self.train:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.5:
                image = ImageOps.flip(image)
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        image = np.asarray(image, dtype=np.float32) / 255.0
        if self.train:
            image = weak_perturb(image, self.noise_std, self.brightness, self.contrast)
        return {"condition": np.ascontiguousarray(image.transpose(2, 0, 1)),
                "label": CLASSES.index(pair.weather), "name": pair.name}
