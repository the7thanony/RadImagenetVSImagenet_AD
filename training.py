from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

from .data import cutmix_data, mixup_criterion, mixup_data
from .models import freeze_backbone, get_stage2_optimizer, partial_unfreeze_top, unfreeze_all
from .settings import TrainingPolicy


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, lr_min=1e-7, warmup_start_factor=0.1):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.lr_min = lr_min
        self.warmup_start_factor = warmup_start_factor
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            progress = self.current_epoch / self.warmup_epochs
            lrs = [base_lr * (self.warmup_start_factor + (1 - self.warmup_start_factor) * progress) for base_lr in self.base_lrs]
        else:
            progress = (self.current_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            lrs = [self.lr_min + (base_lr - self.lr_min) * 0.5 * (1 + np.cos(np.pi * progress)) for base_lr in self.base_lrs]
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr


class EarlyStopping:
    def __init__(self, patience=12, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.counter = 0
        self.best_state = None

    def step(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
        else:
            self.counter += 1

    def should_stop(self):
        return self.counter >= self.patience

    def restore_best(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
            print(f"  Restored best weights (val_loss={self.best_loss:.4f})")


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, accum_steps=1, use_mixup=False, mixup_alpha=0.2):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    optimizer.zero_grad()

    for step, (imgs, labels) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if use_mixup and np.random.rand() < 0.5:
            if np.random.rand() < 0.5:
                imgs, labels_a, labels_b, lam = mixup_data(imgs, labels, alpha=mixup_alpha, device=device)
            else:
                imgs, labels_a, labels_b, lam = cutmix_data(imgs, labels, alpha=1.0, device=device)
            with autocast():
                logits = model(imgs)
                base_criterion = nn.CrossEntropyLoss(weight=getattr(criterion, "weight", None))
                loss = mixup_criterion(base_criterion, logits, labels_a, labels_b, lam) / accum_steps
            preds = logits.argmax(dim=1)
            correct += (preds == labels_a).sum().item()
        else:
            with autocast():
                logits = model(imgs)
                loss = criterion(logits, labels) / accum_steps
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()

        scaler.scale(loss).backward()
        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps
        total += labels.size(0)

    return total_loss / len(loader), correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast():
            logits = model(imgs)
            loss = criterion(logits, labels)
        total_loss += loss.item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total


def train_model(model, model_family, pretrain, policy: TrainingPolicy, train_loader, test_loader, class_weights, device, save_dir, exp_name):
    os.makedirs(save_dir, exist_ok=True)
    set_seed()

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = GradScaler()
    history = []
    best_model_path = os.path.join(save_dir, f"{exp_name}_best.pth")

    print("\n" + "=" * 60)
    print(f"  STAGE 1 — Frozen backbone ({policy.stage1_epochs} epochs)")
    print(f"  Head LR: {policy.stage1_head_lr:.0e}")
    print("=" * 60)
    freeze_backbone(model, model_family)
    optimizer_s1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=policy.stage1_head_lr,
        weight_decay=policy.weight_decay,
    )
    scheduler_s1 = WarmupCosineScheduler(
        optimizer_s1,
        warmup_epochs=policy.warmup_stage1,
        total_epochs=policy.stage1_epochs,
        lr_min=1e-6,
        warmup_start_factor=0.3,
    )
    es1 = EarlyStopping(patience=8)

    for epoch in range(1, policy.stage1_epochs + 1):
        start = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model,
            train_loader,
            optimizer_s1,
            criterion,
            device,
            scaler,
            accum_steps=policy.grad_accum_steps,
            use_mixup=policy.use_mixup,
            mixup_alpha=policy.mixup_alpha,
        )
        va_loss, va_acc = validate(model, test_loader, criterion, device)
        scheduler_s1.step()
        es1.step(va_loss, model)
        history.append(dict(stage=1, epoch=epoch, tr_loss=tr_loss, tr_acc=tr_acc, va_loss=va_loss, va_acc=va_acc))
        print(
            f"  [S1 Ep {epoch:02d}/{policy.stage1_epochs}] loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} | lr={optimizer_s1.param_groups[0]['lr']:.2e} | {time.time()-start:.1f}s"
        )

    print("\n" + "=" * 60)
    if policy.partial_unfreeze:
        print(f"  STAGE 2 — Partial unfreeze top layers ({policy.stage2_epochs} epochs) [{pretrain}]")
    else:
        print(f"  STAGE 2 — Unfreeze all layers ({policy.stage2_epochs} epochs) [{pretrain}]")
    print(f"  LR head/backbone: {policy.stage2_head_lr:.0e}/{policy.stage2_backbone_lr:.0e} | Weight decay: {policy.weight_decay:.0e}")
    print("=" * 60)

    if policy.partial_unfreeze:
        partial_unfreeze_top(model, model_family)
    else:
        unfreeze_all(model)

    optimizer_s2 = get_stage2_optimizer(
        model,
        model_family,
        policy.stage2_head_lr,
        policy.stage2_backbone_lr,
        policy.weight_decay,
    )
    scheduler_s2 = WarmupCosineScheduler(
        optimizer_s2,
        warmup_epochs=policy.warmup_stage2,
        total_epochs=policy.stage2_epochs,
        lr_min=1e-7,
        warmup_start_factor=0.3,
    )
    es2 = EarlyStopping(patience=policy.patience)

    for epoch in range(1, policy.stage2_epochs + 1):
        start = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model,
            train_loader,
            optimizer_s2,
            criterion,
            device,
            scaler,
            accum_steps=policy.grad_accum_steps,
            use_mixup=policy.use_mixup,
            mixup_alpha=policy.mixup_alpha,
        )
        va_loss, va_acc = validate(model, test_loader, criterion, device)
        scheduler_s2.step()
        es2.step(va_loss, model)
        history.append(dict(stage=2, epoch=epoch, tr_loss=tr_loss, tr_acc=tr_acc, va_loss=va_loss, va_acc=va_acc))
        if va_loss <= es2.best_loss:
            torch.save(model.state_dict(), best_model_path)
        print(
            f"  [S2 Ep {epoch:02d}/{policy.stage2_epochs}] loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} | lr_b={optimizer_s2.param_groups[0]['lr']:.2e} lr_h={optimizer_s2.param_groups[1]['lr']:.2e} | {time.time()-start:.1f}s"
        )
        if es2.should_stop():
            print(f"  Early stopping at epoch {epoch}")
            break

    es2.restore_best(model)
    hist_path = os.path.join(save_dir, f"{exp_name}_history.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"\n  Training history saved -> {hist_path}")
    print(f"  Best model saved      -> {best_model_path}")
    return model, history
