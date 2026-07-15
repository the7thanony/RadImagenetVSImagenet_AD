# radimagenet_vs_imagenet

Modular, DRY transfer-learning pipeline for comparing RadImageNet and ImageNet pretraining on Alzheimer MRI classification tasks.

## What this package contains

- Shared data loading, stratified splitting, transforms, and weighted sampling
- Shared model factories for ResNet50, DenseNet121, and InceptionV3
- Shared two-stage training with AMP, warmup scheduling, gradient clipping, and early stopping
- Shared evaluation, confusion matrix plotting, training curves, TTA, and Grad-CAM
- Shared experiment registries and comparison-table reporting

## Run

From the repository root:

```bash
python -m radimagenet_vs_imagenet root
python -m radimagenet_vs_imagenet adni3
python -m radimagenet_vs_imagenet oasis
python -m radimagenet_vs_imagenet all
```

## Directory scope

This modular code lives only inside `radimagenet_vs_imagenet` and does not modify the existing pipeline scripts in the repository root or the legacy subfolders.

## Optional dataset overrides

You can override the default dataset paths with environment variables:

- `RADIMAGENET_OASIS_TRAIN_DIR`
- `RADIMAGENET_OASIS_TEST_DIR`
- `RADIMAGENET_ADNI_TRAIN_DIR`
- `RADIMAGENET_ADNI_TEST_DIR`
- `RADIMAGENET_ADNI3_ROOT_DIR`
# radimagenet_vs_imagenet

This directory contains a modular, DRY version of the transfer-learning pipeline used in the paper.

## Run

From the repository root:

```bash
python -m radimagenet_vs_imagenet root
python -m radimagenet_vs_imagenet adni3
python -m radimagenet_vs_imagenet oasis
python -m radimagenet_vs_imagenet all
```

## What is shared

- Dataset collection, transforms, and loaders
- ResNet50, DenseNet121, and InceptionV3 model factories
- Two-stage training with warmup, early stopping, and AMP
- Evaluation, confusion matrices, training curves, and TTA
- Grad-CAM visualization
- Comparison table generation
