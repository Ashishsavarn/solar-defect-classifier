"""Train or resume a deterministic sequence of validation-selected trials."""

import json
import logging
import sys
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import Panels, fingerprint, options, split_data
from src.models import from_config


def atomic_save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(value, indent=2))
    else:
        torch.save(value, tmp)
    tmp.replace(path)


def restore(ck, net, optimizer, scheduler, scaler):
    net.load_state_dict(ck["model_state_dict"])
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    scheduler.load_state_dict(ck["scheduler_state_dict"])
    if scaler.is_enabled() and ck["scaler"]:
        scaler.load_state_dict(ck["scaler"])
    return ck["epoch"]


def run_epoch(net, loader, device, scaler, optimizer=None, weights=None):
    training = optimizer is not None
    net.train(training)
    if training and hasattr(net, "features"):
        for block in net.features:
            if not any(p.requires_grad for p in block.parameters()):
                block.eval()  # Keep frozen batch statistics fixed.
    total, truth, preds = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=scaler.is_enabled()):
                logits = net(x)
                loss = torch.nn.functional.cross_entropy(logits, y, weight=weights)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(y)
            truth.extend(y.tolist())
            preds.extend(logits.detach().argmax(1).tolist())
    return total / len(truth), float(
        f1_score(truth, preds, average="macro", zero_division=0)
    )


def train(cfg):
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last_checkpoint.pt"
    ck = None
    history, best, start = [], -1.0, 0
    if cfg["resume"]:
        source = last if cfg["resume"] is True else Path(cfg["resume"])
        ck = torch.load(source, map_location="cpu", weights_only=True)
        base = ck["base_config"]
        base["epochs"] = max(base["epochs"], cfg["epochs"])
        for key in ("data_dir", "output_dir", "workers", "amp"):
            base[key] = cfg[key]
        cfg = base
        history, best, start = ck["history"], ck["best_val_f1"], ck["trial"]
        if source.resolve().parent != out.resolve():
            import shutil

            shutil.copyfile(source.parent / "best_model.pt", out / "best_model.pt")
    parts = split_data(cfg)
    signature = fingerprint(parts)
    if ck and signature != ck["fingerprint"]:
        raise ValueError("Dataset or partitions changed since checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trials = list(ParameterGrid(cfg["grid"])) if cfg["tune"] else [{}]
    logging.info("%s | %d trial(s)", device, len(trials))
    loaders = [
        DataLoader(
            Panels(parts[k], cfg["image_size"], k == "train"),
            batch_size=cfg["batch_size"],
            shuffle=k == "train",
            num_workers=cfg["workers"],
            pin_memory=device.type == "cuda",
        )
        for k in ("train", "val")
    ]
    if cfg["epochs"] < 1:
        raise ValueError("epochs must be positive")
    weights = None
    if cfg.get("balance"):
        counts = torch.bincount(torch.tensor([label for _, label, _ in parts["train"]]))
        weights = counts.float().rsqrt().to(device)
    for trial in range(start, len(trials)):
        spec = {**cfg, **trials[trial]}
        torch.manual_seed(cfg["seed"])
        net = from_config(spec, init=ck is None).to(device)
        opt = torch.optim.AdamW(
            (p for p in net.parameters() if p.requires_grad),
            lr=spec["lr"],
            weight_decay=spec["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
        scaler = torch.amp.GradScaler(
            device.type, enabled=device.type == "cuda" and cfg["amp"]
        )
        completed = restore(ck, net, opt, scheduler, scaler) if ck else 0
        ck = None
        for epoch in range(completed + 1, cfg["epochs"] + 1):
            # Recreate loader order, dropout and augmentation streams after a restart.
            torch.manual_seed(cfg["seed"] + epoch)
            loss, f1 = run_epoch(net, loaders[0], device, scaler, opt, weights)
            val_loss, score = run_epoch(net, loaders[1], device, scaler)
            row = dict(
                trial=trial,
                epoch=epoch,
                train_loss=loss,
                train_f1=f1,
                val_loss=val_loss,
                val_f1=score,
                learning_rate=opt.param_groups[0]["lr"],
                **{k: spec[k] for k in ("model", "lr", "weight_decay", "dropout")},
            )
            logging.info("%s", row)
            history.append(row)
            scheduler.step()
            improved = score > best
            best = max(best, score)
            state = dict(
                epoch=epoch,
                model_state_dict=net.state_dict(),
                optimizer_state_dict=opt.state_dict(),
                scheduler_state_dict=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                best_val_f1=best,
                class_names=cfg["class_names"],
                config=spec,
                base_config=cfg,
                trial=trial,
                history=history,
                fingerprint=signature,
            )
            if improved:
                atomic_save(out / "best_model.pt", state)
            atomic_save(out / "metrics_history.json", history)
            atomic_save(last, state)
            del state
    return history


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train(options(training=True))
