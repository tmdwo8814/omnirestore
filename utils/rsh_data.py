"""Paired RSH data, independent of the legacy CDD-11 loader."""

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import random


CLASSES = ("haze", "rain", "snow")
SUBDIRS = {
    "train": ("labeled/RESIDE-OTS", "labeled/Outdoor-Rain", "labeled/Snow100K-L"),
    "val": ("val/RESIDE_OTS", "val/Outdoor-Rain", "val/Snow100K-L"),
}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".tif", ".tiff"}


@dataclass(frozen=True)
class Pair:
    image: str
    target: str
    weather: str
    name: str


def image_files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing image directory: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)


def collect_pairs(root, split):
    """Match relative stems first; support the standard RESIDE haze suffix."""
    pairs = []
    for weather, subdir in zip(CLASSES, SUBDIRS[split]):
        base = Path(root) / subdir
        inputs, targets = image_files(base / "input"), image_files(base / "gt")
        if not inputs or not targets:
            raise ValueError(f"Empty input/gt directory: {base}")
        relative, stems = {}, {}
        for target in targets:
            key = target.relative_to(base / "gt").with_suffix("").as_posix().lower()
            if key in relative:
                raise ValueError(f"Ambiguous GT relative stem: {base / 'gt' / key}")
            relative[key] = target
            stems.setdefault(target.stem.lower(), []).append(target)
        for image in inputs:
            rel = image.relative_to(base / "input")
            target = relative.get(rel.with_suffix("").as_posix().lower())
            if target is None:
                matches = stems.get(image.stem.lower(), [])
                if not matches and weather == "haze":
                    matches = stems.get(image.stem.split("_", 1)[0].lower(), [])
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly one GT for {image}, found {len(matches)}")
                target = matches[0]
            pairs.append(Pair(str(image.resolve()), str(target.resolve()), weather, rel.as_posix()))
    return pairs


def counts(pairs):
    return {weather: sum(p.weather == weather for p in pairs) for weather in CLASSES}


def require_validation_counts(pairs, expected=1250):
    actual = counts(pairs)
    if expected and any(value != expected for value in actual.values()):
        raise ValueError(f"Expected {expected} validation pairs per weather, got {actual}")
    return actual


def evaluation_indices(length, rank, world):
    if world < 1 or not 0 <= rank < world:
        raise ValueError("Invalid evaluation rank/world size")
    return list(range(rank, length, world))


def validate_pairs(pairs):
    """Inspect every input/GT header, including pairs not reached by a short run."""
    from PIL import Image

    for pair in pairs:
        with Image.open(pair.image) as image, Image.open(pair.target) as target:
            if image.size != target.size:
                raise ValueError(f"Input/GT size mismatch: {pair.image} {image.size}, {pair.target} {target.size}")


def reject_overlap(train, val, hash_targets=False):
    """Also catch copied clean images across splits when hashing is requested."""
    train_paths = {p.image for p in train} | {p.target for p in train}
    val_paths = {p.image for p in val} | {p.target for p in val}
    if train_paths & val_paths:
        raise ValueError("Train/validation reuse the same file paths")
    if hash_targets:
        def digest(path):
            # Pixel hashes catch identical images re-encoded as PNG/JPEG when pixels agree.
            from PIL import Image
            with Image.open(path) as image:
                image = image.convert("RGB")
                return hashlib.sha256(str(image.size).encode() + image.tobytes()).digest()

        known = {digest(path): path for path in sorted({p.target for p in train})}
        for path in sorted({p.target for p in val}):
            if digest(path) in known:
                raise ValueError(f"Identical GT pixels in train and validation: {known[digest(path)]}, {path}")


def manifest(pairs):
    return [asdict(pair) for pair in pairs]


class PairedImages:
    """Return global conditioning RGB and an aligned restoration crop in [0,1]."""

    def __init__(self, pairs, train, crop_size=256, embedder_size=224):
        self.pairs, self.train = pairs, train
        self.crop_size, self.embedder_size = crop_size, embedder_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        import numpy as np
        from PIL import Image, ImageOps

        pair = self.pairs[index]
        with Image.open(pair.image) as source:
            image = source.convert("RGB")
        with Image.open(pair.target) as source:
            target = source.convert("RGB")
        if image.size != target.size:
            raise ValueError(f"Input/GT size mismatch: {pair.image}, {pair.target}")
        if self.train:
            if random.random() < 0.5:
                image, target = ImageOps.mirror(image), ImageOps.mirror(target)
            if random.random() < 0.5:
                image, target = ImageOps.flip(image), ImageOps.flip(target)
            rotation = random.randrange(4)
            if rotation:
                operation = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[rotation - 1]
                image, target = image.transpose(operation), target.transpose(operation)
        # Match inference: condition on the whole image, not the restoration crop.
        condition = image.resize((self.embedder_size, self.embedder_size), Image.Resampling.BILINEAR)
        x, y = np.array(image), np.array(target)
        if self.train:
            height, width = x.shape[:2]
            pad_h, pad_w = max(0, self.crop_size - height), max(0, self.crop_size - width)
            padding = ((0, pad_h), (0, pad_w), (0, 0))
            mode = "reflect" if min(height, width) > 1 else "edge"
            x, y = np.pad(x, padding, mode=mode), np.pad(y, padding, mode=mode)
            top = random.randint(0, x.shape[0] - self.crop_size)
            left = random.randint(0, x.shape[1] - self.crop_size)
            x = x[top:top + self.crop_size, left:left + self.crop_size]
            y = y[top:top + self.crop_size, left:left + self.crop_size]

        def chw(array):
            return np.ascontiguousarray(np.asarray(array, dtype=np.float32).transpose(2, 0, 1) / 255.0)

        return {"input": chw(x), "target": chw(y), "condition": chw(condition),
                "label": CLASSES.index(pair.weather), "weather": pair.weather, "name": pair.name}
