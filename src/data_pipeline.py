"""Shared configuration, synthetic panels and reproducible image partitions."""

import argparse
import hashlib
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("/content/drive/MyDrive/solar-defect-project")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def default_root():
    return DRIVE if Path("/content").is_dir() else Path(".")


def options(training=False):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=ROOT / "configs/config.yaml")
    p.add_argument("--data-dir")
    p.add_argument("--output-dir")
    p.add_argument("--generate-sample-data", action="store_true")
    p.add_argument("--samples-per-class", type=int)
    if training:
        for key in ("epochs", "batch-size", "fine-tune-blocks", "workers"):
            p.add_argument("--" + key, type=int)
        for key in ("lr", "weight-decay", "dropout"):
            p.add_argument("--" + key, type=float)
        for key in ("amp", "tune", "pretrained"):
            p.add_argument("--" + key, action=argparse.BooleanOptionalAction)
        p.add_argument("--model")
        p.add_argument("--resume", nargs="?", const=True)
    args = vars(p.parse_args())
    cfg = yaml.safe_load(Path(args.pop("config")).read_text())
    for key in ("data_dir", "output_dir"):
        cfg[key] = str(default_root() / cfg[key])
    cfg.update({k: v for k, v in args.items() if v is not None})
    if cfg.pop("generate_sample_data"):
        generate(
            cfg["data_dir"], cfg["class_names"], cfg["samples_per_class"], cfg["seed"]
        )
    return cfg


def sample_image(label, seed):
    """Render a blue silicon cell grid with reflections and class-specific overlays."""
    rng = np.random.default_rng(seed)
    n = 320
    panel = Image.new("RGB", (n, n), "#98aec1")
    d = ImageDraw.Draw(panel)
    for x in range(0, n, 80):
        for y in range(0, n, 80):
            v = int(rng.integers(0, 28))
            d.rounded_rectangle(
                (x + 1, y + 1, x + 78, y + 78), 6, (9 + v, 33 + v, 66 + v)
            )
            for i in range(5, 77, 5):
                d.line((x + 3, y + i, x + 76, y + i), (42 + v, 64 + v, 100 + v))
            for i in (20, 60):
                d.line((x + i, y + 2, x + i, y + 77), "#a5b5c8", 2)
    x, y = map(int, rng.integers(85, 235, 2))
    if label == "crack":
        for angle in rng.uniform(0, 6.28, 6):
            a, b = x, y
            for _ in range(int(rng.integers(6, 19))):
                u, v = (
                    a + 9 * np.cos(angle) + rng.normal(0, 4),
                    b + 9 * np.sin(angle) + rng.normal(0, 4),
                )
                d.line((a, b, u, v), "#060917", 3)
                d.line((a + 1, b, u + 1, v), "#d8e2ea")
                a, b = u, v
    elif label in ("hotspot", "electrical_damage", "dust"):
        layer = Image.new("RGBA", panel.size)
        brush = ImageDraw.Draw(layer)
        if label == "dust":
            for _ in range(3200):
                a, b = rng.integers(0, n, 2)
                r = rng.uniform(0.5, 5)
                brush.ellipse(
                    (a - r, b - r, a + r, b + r),
                    (198, 173, 130, int(rng.integers(30, 180))),
                )
        else:
            colors = (
                ["#be320088", "#ff7200cc", "#ffe878ff"]
                if label == "hotspot"
                else ["#794129cc", "#34221aff", "#0a0908ff"]
            )
            for r, color in zip((45, 29, 14), colors):
                brush.ellipse((x - r, y - r, x + r, y + r), color)
        panel = Image.alpha_composite(
            panel.convert("RGBA"),
            layer.filter(ImageFilter.GaussianBlur(1 if label == "dust" else 6)),
        ).convert("RGB")
    elif label != "clean":
        raise ValueError(f"No synthetic renderer for {label}")
    yy, xx = np.mgrid[:n, :n]
    glare = 38 * np.exp(-(((xx + yy - rng.uniform(0, 640)) / 95) ** 2))
    pixels = (
        np.asarray(panel) * rng.uniform(0.8, 1.2)
        + glare[:, :, None]
        + rng.normal(0, 4, (n, n, 1))
    )
    return Image.fromarray(np.clip(pixels, 0, 255).astype("uint8"))


def generate(root, names, count, seed):
    root = Path(root)
    if any(p.suffix.lower() in EXTENSIONS for p in root.rglob("*")):
        logging.warning("Images already present in %s, skipping generation", root)
        return
    for i, name in enumerate(names):
        (root / name).mkdir(parents=True, exist_ok=True)
        for j in range(count):
            sample_image(name, seed + i * count + j).save(
                root / name / f"sample_{j:04}.jpg", quality=94
            )


def split_data(cfg):
    root = Path(cfg["data_dir"])
    ratios = np.array(cfg["split"])
    if ratios.shape != (3,) or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("Expected three positive split fractions summing to one")
    parts = {k: [] for k in ("train", "val", "test")}
    rng = np.random.default_rng(cfg["seed"])
    seen = {}
    for i, name in enumerate(cfg["class_names"]):
        rows = []
        for path in sorted((root / name).rglob("*")):
            if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                continue
            try:
                with Image.open(path) as im:
                    rgb = im.convert("RGB")
                    digest = hashlib.sha256(
                        str(rgb.size).encode() + rgb.tobytes()
                    ).hexdigest()
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                logging.warning("Skipping %s: %s", path, exc)
                continue
            if digest in seen:
                if seen[digest] != i:
                    raise ValueError(f"Contradictory labels for duplicate {path}")
                continue
            seen[digest] = i
            rows.append((path.resolve(), i, digest))
        n = len(rows)
        if n < 3:
            raise ValueError(
                f"Need at least three unique readable images in {root / name}"
            )
        rng.shuffle(rows)
        a = min(n - 2, max(1, round(n * ratios[0])))
        b = min(n - 1, max(a + 1, round(n * sum(ratios[:2]))))
        for subset, block in zip(parts.values(), (rows[:a], rows[a:b], rows[b:])):
            subset.extend(block)
    paths, hashes = set(), set()
    for key, rows in parts.items():
        logging.info(
            "%s %s", key, dict(Counter(cfg["class_names"][r[1]] for r in rows))
        )
        for path, _, digest in rows:
            if path in paths or digest in hashes:
                raise AssertionError(f"Data leakage: {path}")
            paths.add(path)
            hashes.add(digest)
    return parts


def fingerprint(parts):
    return hashlib.sha256(
        repr([(k, i, h) for k, rows in parts.items() for _, i, h in rows]).encode()
    ).hexdigest()


def preprocess(size=224, train=False):
    ops = [T.Resize((size, size))]
    if train:
        ops.extend(
            [
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(10),
                T.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        )
    return T.Compose(
        ops + [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )


class Panels(Dataset):
    def __init__(self, rows, size, train=False):
        self.rows = rows
        self.transform = preprocess(size, train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label, _ = self.rows[index]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    split_data(options())
