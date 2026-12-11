"""Prepare the pinned Raptor Maps archive outside the source tree."""

import argparse
import hashlib
import io
import json
import shutil
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

BASE = "https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/88e2d1febbcefe401c17ec80b8973f36a02a1653/"
ARCHIVE = "2020-02-14_InfraredSolarModules.zip"
SHA = "b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e"
LABELS = [
    "No-Anomaly",
    "Cell",
    "Cell-Multi",
    "Cracking",
    "Hot-Spot",
    "Hot-Spot-Multi",
    "Shadowing",
    "Diode",
    "Diode-Multi",
    "Vegetation",
    "Soiling",
    "Offline-Module",
]


def prepare(root, work):
    root.mkdir(parents=True, exist_ok=True)
    for name in ("LICENSE", ARCHIVE):
        dest = root / name
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            with (
                urllib.request.urlopen(BASE + name, timeout=90) as response,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            if name == ARCHIVE and hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA:
                raise ValueError("Unexpected Raptor Maps download")
            tmp.replace(dest)
    if hashlib.sha256((root / ARCHIVE).read_bytes()).hexdigest() != SHA:
        raise ValueError("Invalid cached archive. Move it aside and retry.")
    work.mkdir(parents=True, exist_ok=True)
    data = Path(tempfile.mkdtemp(dir=work, prefix="panels-"))
    groups = defaultdict(list)
    counts = Counter()
    with zipfile.ZipFile(root / ARCHIVE) as z:
        base = "InfraredSolarModules/"
        rows = json.loads(z.read(base + "module_metadata.json"))
        for row in rows.values():
            name = base + row["image_filepath"]
            with Image.open(io.BytesIO(z.read(name))) as im:
                digest = hashlib.sha256(im.convert("RGB").tobytes()).digest()
            groups[digest].append((row["anomaly_class"], name))
        for label in LABELS:
            (data / label).mkdir()
        for group in groups.values():
            if len({label for label, _ in group}) > 1:
                continue
            label, name = min(group)
            (data / label / Path(name).name).write_bytes(z.read(name))
            counts[label] += 1
    if (
        len(rows) != 20000
        or sum(counts.values()) != 19972
        or set(counts) != set(LABELS)
    ):
        raise ValueError("Unexpected archive contents")
    print(counts)
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    cfg.update(
        class_names=LABELS,
        data_dir=str(data.resolve()),
        output_dir=str((root / "models").resolve()),
        dataset="RaptorMaps-IR",
        image_size=64,
        batch_size=128,
        epochs=5,
        balance=True,
        workers=2,
    )
    (work / "infrared.yaml").write_text(yaml.safe_dump(cfg))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    prepare(args.root, args.work)
