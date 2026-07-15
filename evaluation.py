from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from torch.cuda.amp import autocast

from .data import ImageSamplesDataset, get_tta_transforms


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast():
            logits = model(imgs)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_probs.extend(probs)
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def compute_specificity(cm):
    specificities = []
    total = cm.sum()
    for idx in range(cm.shape[0]):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = total - tp - fp - fn
        denom = tn + fp
        specificities.append(float(tn) / denom if denom > 0 else 0.0)
    return specificities


def compute_metrics(labels, preds, probs, class_names):
    num_classes = len(class_names)
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average="macro", zero_division=0)
    recall = recall_score(labels, preds, average="macro", zero_division=0)
    f1_macro = f1_score(labels, preds, average="macro", zero_division=0)
    f1_weighted = f1_score(labels, preds, average="weighted", zero_division=0)
    f1_per_class = f1_score(labels, preds, average=None, zero_division=0)

    probs_sum = probs.sum(axis=1, keepdims=True)
    probs_sum[probs_sum == 0] = 1.0
    probs_normalized = probs / probs_sum

    auc_macro = 0.0
    auc_per_class = [0.0] * num_classes
    try:
        if num_classes == 2:
            auc_macro = roc_auc_score(labels, probs_normalized[:, 1])
            auc_per_class = [auc_macro, auc_macro]
        else:
            lb = label_binarize(labels, classes=list(range(num_classes)))
            valid = []
            for idx in range(num_classes):
                y_true = lb[:, idx]
                if np.unique(y_true).size < 2:
                    continue
                cls_auc = roc_auc_score(y_true, probs_normalized[:, idx])
                auc_per_class[idx] = cls_auc
                valid.append(cls_auc)
            auc_macro = float(np.mean(valid)) if valid else 0.0
    except Exception as exc:
        print(f"  AUC computation warning: {exc}")

    cm = confusion_matrix(labels, preds)
    specificity = compute_specificity(cm)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": float(np.mean(specificity)) if specificity else 0.0,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "auc_macro": auc_macro,
    }
    for idx, cls in enumerate(class_names):
        metrics[f"f1_{cls}"] = f1_per_class[idx] if idx < len(f1_per_class) else 0.0
        metrics[f"auc_{cls}"] = auc_per_class[idx] if idx < len(auc_per_class) else 0.0
        metrics[f"specificity_{cls}"] = specificity[idx] if idx < len(specificity) else 0.0
    print("\n" + "=" * 50)
    print("  CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))
    print(f"  Macro AUC-ROC : {auc_macro:.4f}")
    print(f"  Weighted F1   : {f1_weighted:.4f}")
    return metrics, cm


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(max(5, len(class_names) * 1.5), max(4, len(class_names) * 1.5)))
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        ax=ax,
    )
    for row_idx in range(len(class_names)):
        for col_idx in range(len(class_names)):
            ax.text(col_idx + 0.5, row_idx + 0.72, f"({cm[row_idx, col_idx]})", ha="center", va="center", fontsize=8, color="gray")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved -> {save_path}")


def plot_training_curves(history, save_path, exp_name):
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    stage1_end = df[df["stage"] == 1]["epoch"].max() if 1 in df["stage"].values else 0
    colors = {"train": "#2196F3", "val": "#F44336"}
    for ax, metric, ylabel in zip(axes, [("tr_loss", "va_loss"), ("tr_acc", "va_acc")], ["Loss", "Accuracy"]):
        ax.plot(range(1, len(df) + 1), df[metric[0]], color=colors["train"], label="Train", linewidth=2)
        ax.plot(range(1, len(df) + 1), df[metric[1]], color=colors["val"], label="Test", linewidth=2)
        if stage1_end > 0 and stage1_end < len(df):
            ax.axvline(x=stage1_end + 0.5, color="gray", linestyle="--", linewidth=1.2, label="Stage 1->2")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"{ylabel} — {exp_name}", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved -> {save_path}")


def evaluate_and_save(model, test_loader, device, class_names, history, save_dir, exp_name):
    os.makedirs(save_dir, exist_ok=True)
    labels, preds, probs = get_predictions(model, test_loader, device)
    metrics, cm = compute_metrics(labels, preds, probs, class_names)

    metrics_path = os.path.join(save_dir, f"{exp_name}_metrics.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"  Metrics saved -> {metrics_path}")

    cm_path = os.path.join(save_dir, f"{exp_name}_confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path, title=f"Confusion Matrix — {exp_name}")

    if history:
        curve_path = os.path.join(save_dir, f"{exp_name}_training_curves.png")
        plot_training_curves(history, curve_path, exp_name)

    return metrics


@torch.no_grad()
def predict_with_tta(model, image_path, tta_transforms, device):
    from PIL import Image

    model.eval()
    img = Image.open(image_path).convert("RGB")
    all_probs = []
    for transform in tta_transforms:
        tensor = transform(img).unsqueeze(0).to(device)
        with autocast():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
    return np.mean(all_probs, axis=0)[0]


@torch.no_grad()
def evaluate_with_tta(model, dataset, device, num_classes):
    model.eval()
    image_size = dataset.transform.transforms[0].size[0] if hasattr(dataset.transform, "transforms") else 224
    tta_transforms = get_tta_transforms(image_size)
    all_labels, all_preds, all_probs = [], [], []
    for img_path, label in dataset.samples:
        probs = predict_with_tta(model, img_path, tta_transforms, device)
        pred = int(np.argmax(probs))
        all_labels.append(label)
        all_preds.append(pred)
        all_probs.append(probs)
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    accuracy = (all_preds == all_labels).mean()
    report = classification_report(all_labels, all_preds, target_names=dataset.class_names, digits=4, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    try:
        if num_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
    except Exception:
        auc = 0.0
    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": cm,
        "auc_roc": auc,
        "predictions": all_preds,
        "probabilities": all_probs,
        "labels": all_labels,
    }
