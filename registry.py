from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .settings import (
    DEFAULT_ADNI3_ROOT_DIR,
    DEFAULT_ADNI_TEST_DIR,
    DEFAULT_ADNI_TRAIN_DIR,
    DEFAULT_OASIS_TEST_DIR,
    DEFAULT_OASIS_TRAIN_DIR,
    DEFAULT_OUTPUT_ROOT,
    DatasetSpec,
    ExperimentSpec,
    SuiteSpec,
    TrainingPolicy,
    as_tuple,
)


OASIS_CLASSES = as_tuple(("MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"))
ADNI_CLASSES = as_tuple(("AD", "CN"))
ADNI3_CLASSES = as_tuple(("AD", "CN", "CI"))


def build_policy(pretrain: str) -> TrainingPolicy:
    if pretrain == "RadImageNet":
        return TrainingPolicy(stage1_head_lr=1e-3)
    return TrainingPolicy(stage1_head_lr=5e-3)


def _suite_output_root(name: str, base: Path | None = None) -> Path:
    return (base or DEFAULT_OUTPUT_ROOT) / name


def _make_experiment(name: str, dataset: DatasetSpec, model_family: str, pretrain: str, output_root: Path) -> ExperimentSpec:
    return ExperimentSpec(
        name=name,
        dataset=dataset,
        model_family=model_family,
        pretrain=pretrain,
        output_dir=output_root / name,
    )


def build_root_suite(output_root: Path | None = None) -> SuiteSpec:
    suite_root = _suite_output_root("root_suite", output_root)
    oasis = DatasetSpec(
        name="OASIS",
        class_names=OASIS_CLASSES,
        image_size=224,
        train_dir=DEFAULT_OASIS_TRAIN_DIR,
        test_dir=DEFAULT_OASIS_TEST_DIR,
        use_sampler=True,
    )
    adni = DatasetSpec(
        name="ADNI",
        class_names=ADNI_CLASSES,
        image_size=224,
        train_dir=DEFAULT_ADNI_TRAIN_DIR,
        test_dir=DEFAULT_ADNI_TEST_DIR,
        use_sampler=False,
    )
    experiments = (
        _make_experiment("OASIS_ImageNet_ResNet50", oasis, "resnet", "ImageNet", suite_root),
        _make_experiment("OASIS_RadImageNet_ResNet50", oasis, "resnet", "RadImageNet", suite_root),
        _make_experiment("ADNI_ImageNet_ResNet50", adni, "resnet", "ImageNet", suite_root),
        _make_experiment("ADNI_RadImageNet_ResNet50", adni, "resnet", "RadImageNet", suite_root),
    )
    return SuiteSpec(
        name="root",
        experiments=experiments,
        output_root=suite_root,
        caption="Performance Comparison of ImageNet vs. RadImageNet Pretrained ResNet50",
        label="tab:results",
    )


def build_adni3_suite(output_root: Path | None = None) -> SuiteSpec:
    suite_root = _suite_output_root("adni3_suite", output_root)
    base_dataset = DatasetSpec(
        name="ADNI_3_class",
        class_names=ADNI3_CLASSES,
        image_size=224,
        root_dir=DEFAULT_ADNI3_ROOT_DIR,
        use_sampler=False,
    )
    experiments = (
        _make_experiment("ADNI3_ImageNet_ResNet50", base_dataset, "resnet", "ImageNet", suite_root),
        _make_experiment("ADNI3_RadImageNet_ResNet50", base_dataset, "resnet", "RadImageNet", suite_root),
        _make_experiment("ADNI3_ImageNet_DenseNet121", base_dataset, "densenet", "ImageNet", suite_root),
        _make_experiment("ADNI3_RadImageNet_DenseNet121", base_dataset, "densenet", "RadImageNet", suite_root),
        _make_experiment("ADNI3_ImageNet_InceptionV3", replace(base_dataset, image_size=299), "inception", "ImageNet", suite_root),
        _make_experiment("ADNI3_RadImageNet_InceptionV3", replace(base_dataset, image_size=299), "inception", "RadImageNet", suite_root),
    )
    return SuiteSpec(
        name="adni3",
        experiments=experiments,
        output_root=suite_root,
        caption="ADNI 3-class: ImageNet vs RadImageNet transfer learning results",
        label="tab:adni3_results",
    )


def build_oasis_suite(output_root: Path | None = None) -> SuiteSpec:
    suite_root = _suite_output_root("oasis_suite", output_root)
    base_dataset = DatasetSpec(
        name="OASIS",
        class_names=OASIS_CLASSES,
        image_size=224,
        root_dir=DEFAULT_OASIS_TRAIN_DIR,
        use_sampler=False,
    )
    experiments = (
        _make_experiment("OASIS_ImageNet_ResNet50", base_dataset, "resnet", "ImageNet", suite_root),
        _make_experiment("OASIS_RadImageNet_ResNet50", base_dataset, "resnet", "RadImageNet", suite_root),
        _make_experiment("OASIS_ImageNet_DenseNet121", base_dataset, "densenet", "ImageNet", suite_root),
        _make_experiment("OASIS_RadImageNet_DenseNet121", base_dataset, "densenet", "RadImageNet", suite_root),
        _make_experiment("OASIS_ImageNet_InceptionV3", replace(base_dataset, image_size=299), "inception", "ImageNet", suite_root),
        _make_experiment("OASIS_RadImageNet_InceptionV3", replace(base_dataset, image_size=299), "inception", "RadImageNet", suite_root),
    )
    return SuiteSpec(
        name="oasis",
        experiments=experiments,
        output_root=suite_root,
        caption="OASIS: ImageNet vs RadImageNet transfer learning results",
        label="tab:oasis_results",
    )


def build_all_suites(output_root: Path | None = None) -> tuple[SuiteSpec, ...]:
    return (build_root_suite(output_root), build_adni3_suite(output_root), build_oasis_suite(output_root))
