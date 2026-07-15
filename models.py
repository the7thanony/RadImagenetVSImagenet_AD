from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from .settings import DEFAULT_WEIGHTS_DIR


class SimpleClassifierHead(nn.Module):
    def __init__(self, in_features, num_classes, dropout=0.2):
        super().__init__()
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.head(x)


class SingleHiddenHead(nn.Module):
    def __init__(self, in_features, num_classes, hidden_dim=1024, dropout=0.2):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.head(x)


class ClassifierHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.BatchNorm1d(512),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(x)


def _extract_state_dict(raw):
    if isinstance(raw, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in raw and isinstance(raw[key], dict):
                return raw[key]
        return raw
    if hasattr(raw, "state_dict"):
        return raw.state_dict()
    return {}


def _iter_candidate_keys(key):
    yield key
    if key.startswith("module."):
        yield key[len("module.") :]
    if key.startswith("backbone."):
        stripped = key[len("backbone.") :]
        yield stripped
        yield f"features.{stripped}"
    if key.startswith("backbone.features."):
        yield key.replace("backbone.features.", "features.", 1)


def _load_resnet_radimagenet(model, weights_path):
    raw = torch.load(weights_path, map_location="cpu", weights_only=False)
    mapped = {}
    for key, value in raw.items():
        if not key.startswith("backbone."):
            continue
        stripped = key[len("backbone.") :]
        if stripped.startswith("0."):
            new_key = stripped.replace("0.", "conv1.", 1)
        elif stripped.startswith("1."):
            new_key = stripped.replace("1.", "bn1.", 1)
        elif stripped.startswith("4."):
            new_key = stripped.replace("4.", "layer1.", 1)
        elif stripped.startswith("5."):
            new_key = stripped.replace("5.", "layer2.", 1)
        elif stripped.startswith("6."):
            new_key = stripped.replace("6.", "layer3.", 1)
        elif stripped.startswith("7."):
            new_key = stripped.replace("7.", "layer4.", 1)
        else:
            continue
        mapped[new_key] = value
    model.load_state_dict(mapped, strict=False)
    return model


def _load_generic_radimagenet(model, weights_path, head_prefixes):
    raw = torch.load(weights_path, map_location="cpu", weights_only=False)
    src = _extract_state_dict(raw)
    tgt = model.state_dict()
    mapped = {}
    for key, value in src.items():
        for candidate in _iter_candidate_keys(key):
            is_head = any(candidate.startswith(prefix) for prefix in head_prefixes)
            if candidate in tgt and tgt[candidate].shape == value.shape and not is_head:
                mapped[candidate] = value
                break
    model.load_state_dict(mapped, strict=False)
    return model


def build_model(model_family, pretrain, num_classes, head_type="simple", weights_dir=DEFAULT_WEIGHTS_DIR):
    weights_dir = Path(weights_dir)
    if head_type not in {"simple", "single_hidden", "legacy"}:
        raise ValueError(f"Unsupported head_type: {head_type}")

    if model_family == "resnet":
        if pretrain == "ImageNet":
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            model = models.resnet50(weights=None)
            model = _load_resnet_radimagenet(model, weights_dir / "ResNet50.pt")
        in_features = model.fc.in_features
        if head_type == "single_hidden":
            model.fc = SingleHiddenHead(in_features, num_classes, hidden_dim=1024)
        elif head_type == "legacy":
            model.fc = ClassifierHead(in_features, num_classes)
        else:
            model.fc = SimpleClassifierHead(in_features, num_classes)
        return model

    if model_family == "densenet":
        if pretrain == "ImageNet":
            model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        else:
            model = models.densenet121(weights=None)
            model = _load_generic_radimagenet(model, weights_dir / "DenseNet121.pt", ("classifier.",))
        in_features = model.classifier.in_features
        if head_type == "single_hidden":
            model.classifier = SingleHiddenHead(in_features, num_classes, hidden_dim=512)
        elif head_type == "legacy":
            model.classifier = ClassifierHead(in_features, num_classes)
        else:
            model.classifier = SimpleClassifierHead(in_features, num_classes)
        return model

    if model_family == "inception":
        if pretrain == "ImageNet":
            model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
            model.aux_logits = False
            model.AuxLogits = None
        else:
            model = models.inception_v3(weights=None, aux_logits=True)
            model.aux_logits = False
            model.AuxLogits = None
            model = _load_generic_radimagenet(model, weights_dir / "InceptionV3.pt", ("fc.", "AuxLogits."))
        in_features = model.fc.in_features
        if head_type == "single_hidden":
            model.fc = SingleHiddenHead(in_features, num_classes, hidden_dim=1024)
        elif head_type == "legacy":
            model.fc = ClassifierHead(in_features, num_classes)
        else:
            model.fc = SimpleClassifierHead(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model_family: {model_family}")


def freeze_backbone(model, model_family):
    head_name = "classifier" if model_family == "densenet" else "fc"
    for name, param in model.named_parameters():
        if head_name not in name:
            param.requires_grad = False


def partial_unfreeze_top(model, model_family):
    for param in model.parameters():
        param.requires_grad = False
    if model_family == "resnet":
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
        return
    if model_family == "densenet":
        for param in model.features.denseblock4.parameters():
            param.requires_grad = True
        for param in model.features.norm5.parameters():
            param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True
        return
    if model_family == "inception":
        for block_name in ("Mixed_7a", "Mixed_7b", "Mixed_7c"):
            for param in getattr(model, block_name).parameters():
                param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
        return
    raise ValueError(f"Unsupported model_family: {model_family}")


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


def get_stage2_optimizer(model, model_family, lr_head, lr_backbone, weight_decay):
    head_name = "classifier" if model_family == "densenet" else "fc"
    head_params = [param for name, param in model.named_parameters() if head_name in name and param.requires_grad]
    backbone_params = [param for name, param in model.named_parameters() if head_name not in name and param.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )
