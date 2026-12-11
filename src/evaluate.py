"""Evaluate only the validation winner on its original held-out partition."""

import json
import logging
import sys
from pathlib import Path

import torch
from matplotlib.figure import Figure
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import Panels, fingerprint, options, split_data
from src.models import load_model


@torch.inference_mode()
def evaluate(cfg):
    out = Path(cfg["output_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, meta = load_model(out / "best_model.pt", device)
    spec = dict(meta["config"], data_dir=cfg["data_dir"])
    parts = split_data(spec)
    if fingerprint(parts) != meta["fingerprint"]:
        raise ValueError("Dataset or partitions differ from training")
    truth, preds = [], []
    for x, y in DataLoader(
        Panels(parts["test"], spec["image_size"]), batch_size=spec["batch_size"]
    ):
        truth.extend(y.tolist())
        preds.extend(net(x.to(device)).argmax(1).tolist())
    names = meta["class_names"]
    report = classification_report(
        truth, preds, target_names=names, output_dict=True, zero_division=0
    )
    (out / "test_report.json").write_text(json.dumps(report, indent=2))
    fig = Figure(figsize=(8, 7), layout="constrained")
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        truth,
        preds,
        display_labels=names,
        cmap="Blues",
        xticks_rotation=35,
        ax=ax,
        colorbar=False,
    )
    ax.set_title("Held-out panels • " + spec["model"])
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(evaluate(options()), indent=2))
