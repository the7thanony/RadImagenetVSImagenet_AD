from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import torch

from .data import build_dataloaders, compute_class_weights
from .evaluation import evaluate_and_save
from .gradcam import generate_gradcam_figure
from .models import build_model
from .registry import build_adni3_suite, build_all_suites, build_oasis_suite, build_policy, build_root_suite
from .reporting import build_comparison_table
from .training import set_seed, train_model


warnings.filterwarnings("ignore")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _resolve_device(device_name: str):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def run_experiment(experiment, device, seed=42):
    print(f"\n{'#' * 72}")
    print(f"  EXPERIMENT: {experiment.name}")
    print(f"  Model     : {experiment.model_family} | Pretrain: {experiment.pretrain} | Dataset: {experiment.dataset.name}")
    print(f"{'#' * 72}")

    set_seed(seed)
    experiment.output_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/4] Loading data...")
    train_loader, test_loader, train_ds, test_ds = build_dataloaders(
        experiment.dataset,
        batch_size=32,
        num_workers=2,
        seed=seed,
    )

    print("\n[2/4] Building model...")
    model = build_model(experiment.model_family, experiment.pretrain, len(experiment.dataset.class_names), head_type="simple").to(device)
    total_params = sum(param.numel() for param in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    print("\n[3/4] Training...")
    policy = build_policy(experiment.pretrain)
    class_weights = compute_class_weights(train_ds, len(experiment.dataset.class_names), device)
    print(f"  Class weights: {class_weights.cpu().numpy().round(3)}")
    model, history = train_model(
        model=model,
        model_family=experiment.model_family,
        pretrain=experiment.pretrain,
        policy=policy,
        train_loader=train_loader,
        test_loader=test_loader,
        class_weights=class_weights,
        device=device,
        save_dir=experiment.output_dir,
        exp_name=experiment.name,
    )

    print("\n[4/4] Evaluating & generating figures...")
    metrics = evaluate_and_save(
        model=model,
        test_loader=test_loader,
        device=device,
        class_names=experiment.dataset.class_names,
        history=history,
        save_dir=experiment.output_dir,
        exp_name=experiment.name,
    )

    try:
        generate_gradcam_figure(
            model=model,
            model_family=experiment.model_family,
            image_size=experiment.dataset.image_size,
            test_dataset=test_ds,
            device=device,
            class_names=experiment.dataset.class_names,
            save_dir=experiment.output_dir,
            exp_name=experiment.name,
            n_per_class=2,
        )
    except Exception as exc:
        print(f"  Grad-CAM failed: {exc} (non-critical)")

    return {
        "dataset": experiment.dataset.name,
        "model_family": experiment.model_family,
        "pretrain": experiment.pretrain,
        **metrics,
    }


def run_suite(suite, device=None, seed=42):
    device = device or _resolve_device("auto")
    print(f"\nDevice: {device}")
    if torch.cuda.is_available() and device.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")
        print(f"VRAM  : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    suite.output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for experiment in suite.experiments:
        results.append(run_experiment(experiment, device, seed=seed))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    build_comparison_table(results, suite.output_root, suite.caption, suite.label)
    print(f"\nAll outputs saved in: {suite.output_root}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the modular RadImageNet vs ImageNet pipeline.")
    parser.add_argument(
        "suite",
        nargs="?",
        default="all",
        choices=("root", "adni3", "oasis", "all"),
        help="Which experiment suite to run.",
    )
    parser.add_argument("--device", default="auto", help="Device to use: auto, cpu, cuda, etc.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-root", default=None, help="Optional override for the modular output directory.")
    args = parser.parse_args(argv)

    device = _resolve_device(args.device)
    output_root = Path(args.output_root) if args.output_root else None

    if args.suite == "root":
        run_suite(build_root_suite(output_root), device=device, seed=args.seed)
    elif args.suite == "adni3":
        run_suite(build_adni3_suite(output_root), device=device, seed=args.seed)
    elif args.suite == "oasis":
        run_suite(build_oasis_suite(output_root), device=device, seed=args.seed)
    else:
        for suite in build_all_suites(output_root):
            run_suite(suite, device=device, seed=args.seed)


if __name__ == "__main__":
    main()
