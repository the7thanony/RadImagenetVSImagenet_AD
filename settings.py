from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "outputs"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "pretrained_weights"

DEFAULT_OASIS_TRAIN_DIR = Path(os.environ.get("RADIMAGENET_OASIS_TRAIN_DIR", r"D:\Major Project\Alzheimer_s Dataset\train"))
DEFAULT_OASIS_TEST_DIR = Path(os.environ.get("RADIMAGENET_OASIS_TEST_DIR", r"D:\Major Project\Alzheimer_s Dataset\test1"))
DEFAULT_ADNI_TRAIN_DIR = Path(os.environ.get("RADIMAGENET_ADNI_TRAIN_DIR", r"D:\Major Project\ADNI_axial_80\train"))
DEFAULT_ADNI_TEST_DIR = Path(os.environ.get("RADIMAGENET_ADNI_TEST_DIR", r"D:\Major Project\ADNI_axial_80\test"))
DEFAULT_ADNI3_ROOT_DIR = Path(os.environ.get("RADIMAGENET_ADNI3_ROOT_DIR", str(REPO_ROOT / "ADNI_3_class")))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    class_names: tuple[str, ...]
    image_size: int
    train_dir: Path | None = None
    test_dir: Path | None = None
    root_dir: Path | None = None
    test_ratio: float = 0.2
    use_sampler: bool = False


@dataclass(frozen=True)
class TrainingPolicy:
    stage1_epochs: int = 15
    stage2_epochs: int = 40
    stage1_head_lr: float = 5e-3
    stage2_head_lr: float = 1e-3
    stage2_backbone_lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_accum_steps: int = 1
    patience: int = 12
    partial_unfreeze: bool = False
    use_mixup: bool = False
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    warmup_stage1: int = 5
    warmup_stage2: int = 5
    head_type: str = "simple"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    dataset: DatasetSpec
    model_family: str
    pretrain: str
    output_dir: Path
    caption: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    experiments: tuple[ExperimentSpec, ...]
    output_root: Path
    caption: str
    label: str


def as_tuple(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(values)
