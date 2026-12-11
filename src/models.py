"""Model factory and inference shared by the app and evaluation."""

import torch
from torch import nn
from torchvision import models
from src.data_pipeline import preprocess


def build_model(model, num_classes, pretrained=True, fine_tune_blocks=0, dropout=0.3):
    if model == "baseline_cnn":
        layers = []
        channels = 3
        for width in (16, 32, 64, 128):
            layers.extend(
                [
                    nn.Conv2d(
                        channels,
                        width,
                        3,
                        stride=2 if channels == 3 else 1,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            channels = width
        return nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_classes),
        )
    factories = {
        "mobilenet_v2": models.mobilenet_v2,
        "efficientnet_b0": models.efficientnet_b0,
    }
    if model not in factories:
        raise ValueError(f"Unknown architecture {model}")
    net = factories[model](weights="DEFAULT" if pretrained else None)
    net.classifier = nn.Sequential(
        nn.Dropout(dropout), nn.Linear(net.classifier[-1].in_features, num_classes)
    )
    if not -1 <= fine_tune_blocks <= len(net.features):
        raise ValueError("Invalid fine_tune_blocks")
    if fine_tune_blocks >= 0:
        for block in list(net.features)[: len(net.features) - fine_tune_blocks]:
            block.requires_grad_(False)
    return net


def from_config(cfg, init=False):
    return build_model(
        cfg["model"],
        len(cfg["class_names"]),
        init and cfg["pretrained"],
        cfg["fine_tune_blocks"],
        cfg["dropout"],
    )


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = from_config(ck["config"])
    net.load_state_dict(ck["model_state_dict"])
    return net.to(device).eval(), {
        k: ck[k] for k in ("class_names", "config", "epoch", "fingerprint")
    }


@torch.inference_mode()
def predict(net, image, meta):
    x = preprocess(meta["config"]["image_size"])(image.convert("RGB")).unsqueeze(0)
    scores = net(x.to(next(net.parameters()).device)).softmax(1)[0].tolist()
    ranked = sorted(zip(meta["class_names"], scores), key=lambda pair: -pair[1])
    return dict(label=ranked[0][0], confidence=ranked[0][1], probabilities=dict(ranked))
