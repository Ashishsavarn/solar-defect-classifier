import sys
from pathlib import Path
import hashlib
import json
from itertools import combinations

import pytest
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import ROOT, generate, split_data, sample_image
from src.evaluate import evaluate
from src.models import build_model, load_model, predict
from src.train import train, restore

torch.set_num_threads(1)


@pytest.fixture
def cfg(tmp_path):
    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    config.update(
        data_dir=str(tmp_path / "data"),
        output_dir=str(tmp_path),
        epochs=1,
        image_size=64,
        batch_size=8,
        pretrained=False,
    )
    generate(config["data_dir"], config["class_names"], 5, 42)
    return config


def test_partitions(cfg, tmp_path):
    folder = tmp_path / "data/clean"
    (folder / "bad.png").write_bytes(b"not a png")
    with Image.open(folder / "sample_0000.jpg") as im:
        im.save(folder / "duplicate.png")
    parts = split_data(cfg)
    assert parts == split_data(cfg)
    assert [len(rows) for rows in parts.values()] == [15, 5, 5]
    for rows in parts.values():
        assert {r[1] for r in rows} == set(range(5))
    for a, b in combinations(parts.values(), 2):
        for key in (
            lambda r: r[0],
            lambda r: r[2],
            lambda r: hashlib.sha256(r[0].read_bytes()).digest(),
        ):
            assert set(map(key, a)).isdisjoint(map(key, b))


@pytest.mark.parametrize("name", ["baseline_cnn", "mobilenet_v2", "efficientnet_b0"])
def test_forward(name):
    model = build_model(name, 5, pretrained=False).eval()
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 5)


def test_resume(cfg, tmp_path):
    train(cfg)
    ck = torch.load(tmp_path / "last_checkpoint.pt", weights_only=True)
    model = build_model("baseline_cnn", 5, pretrained=False)
    opt = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 3)
    assert (
        restore(ck, model, opt, scheduler, torch.amp.GradScaler("cpu", enabled=False))
        == 1
    )
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, ck["model_state_dict"][key])
    assert scheduler.state_dict() == ck["scheduler_state_dict"]
    assert opt.state
    for i, state in opt.state_dict()["state"].items():
        for key, tensor in state.items():
            assert torch.equal(tensor, ck["optimizer_state_dict"]["state"][i][key])
    history = train(dict(cfg, resume=True, epochs=2))
    assert [row["epoch"] for row in history] == [1, 2]
    assert history == train(
        dict(cfg, epochs=2, output_dir=str(tmp_path / "continuous"))
    )


def test_inference_and_tuning(cfg, tmp_path):
    cfg.update(tune=True, grid={"dropout": [0.1, 0.4]})
    history = train(cfg)
    assert len(history) == 2
    winner = max(history, key=lambda row: row["val_f1"])
    net, meta = load_model(tmp_path / "best_model.pt")
    assert meta["config"]["dropout"] == winner["dropout"]
    result = predict(net, sample_image("crack", 19), meta)
    assert set(result) == {"label", "confidence", "probabilities"}
    scores = result["probabilities"]
    assert set(scores) == set(cfg["class_names"])
    assert result["label"] == next(iter(scores))
    assert result["confidence"] == max(scores.values())
    assert sum(scores.values()) == pytest.approx(1)
    report = evaluate(cfg)
    assert report == json.loads((tmp_path / "test_report.json").read_text())
    assert report["macro avg"]["support"] == 5
    assert (tmp_path / "confusion_matrix.png").is_file()
    sample_image("dust", 999).save(tmp_path / "data/dust/new.png")
    with pytest.raises(ValueError, match="partitions"):
        evaluate(cfg)
