from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .settings import IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_module, _input, output):
            self.activations = output.detach()

        def backward_hook(_module, _grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        score = output[0, class_idx]
        score.backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam).squeeze().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam, class_idx


def get_gradcam_target_layer(model, model_family):
    if model_family == "resnet":
        return model.layer4[-1].conv3
    if model_family == "densenet":
        return model.features.norm5
    if model_family == "inception":
        return model.Mixed_7c
    raise ValueError(f"Unsupported model_family: {model_family}")


def overlay_heatmap(img_pil, cam, image_size, alpha=0.45, colormap="jet"):
    img_np = np.array(img_pil.resize((image_size, image_size))).astype(np.float32) / 255.0
    if img_np.ndim == 2:
        img_np = np.stack([img_np] * 3, axis=-1)
    cam_resized = np.array(Image.fromarray(np.uint8(cam * 255)).resize((image_size, image_size))).astype(np.float32) / 255.0
    heatmap = plt.get_cmap(colormap)(cam_resized)[:, :, :3]
    overlay = alpha * heatmap + (1 - alpha) * img_np
    overlay = np.clip(overlay, 0, 1)
    return Image.fromarray(np.uint8(overlay * 255))


def generate_gradcam_figure(model, model_family, image_size, test_dataset, device, class_names, save_dir, exp_name, n_per_class=2):
    os.makedirs(save_dir, exist_ok=True)
    target_layer = get_gradcam_target_layer(model, model_family)
    gradcam = GradCAM(model, target_layer)

    inv_mean = [-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
    inv_std = [1 / s for s in IMAGENET_STD]
    inv_norm = transforms.Compose(
        [
            transforms.Normalize(mean=[0, 0, 0], std=inv_std),
            transforms.Normalize(mean=inv_mean, std=[1, 1, 1]),
        ]
    )

    class_samples = {i: [] for i in range(len(class_names))}
    for img_tensor, label in test_dataset:
        if len(class_samples[label]) < n_per_class:
            class_samples[label].append(img_tensor)
        if all(len(values) >= n_per_class for values in class_samples.values()):
            break

    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, n_per_class * 2, figsize=(n_per_class * 8, n_classes * 4))
    if n_classes == 1:
        axes = [axes]

    for row_idx, (cls_idx, imgs) in enumerate(class_samples.items()):
        cls_name = class_names[cls_idx]
        col = 0
        for img_t in imgs:
            input_t = img_t.unsqueeze(0).to(device)
            cam, pred_idx = gradcam.generate(input_t, class_idx=cls_idx)
            pred_name = class_names[pred_idx]
            img_disp = inv_norm(img_t).permute(1, 2, 0).numpy()
            img_disp = np.clip(img_disp, 0, 1)
            img_pil = Image.fromarray(np.uint8(img_disp * 255))
            overlay = overlay_heatmap(img_pil, cam, image_size)

            axes[row_idx][col].imshow(img_disp)
            axes[row_idx][col].set_title(f"GT: {cls_name}\nPred: {pred_name}", fontsize=9)
            axes[row_idx][col].axis("off")
            axes[row_idx][col + 1].imshow(overlay)
            axes[row_idx][col + 1].set_title("Grad-CAM", fontsize=9)
            axes[row_idx][col + 1].axis("off")
            col += 2

    plt.suptitle(f"Grad-CAM Visualizations — {exp_name}", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"{exp_name}_gradcam.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Grad-CAM figure saved -> {save_path}")
