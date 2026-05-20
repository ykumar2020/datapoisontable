#!/usr/bin/env python3
"""Food image attack comparison with lazy loading and end-to-end fine-tuning.

The target direction defaults to poisonous -> edible, because that is the
safety-critical mistake for a mushroom classifier. Training uses a lazy
PyTorch Dataset/DataLoader pipeline and a lightweight pretrained backbone that
is fine-tuned by default. Attack success for evasion methods is conditional on
clean correctness.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights, VGG16_Weights

try:  # Optional community-vetted robustness backend for FGSM/PGD.
    import torchattacks  # type: ignore
except ImportError:  # pragma: no cover - environment dependent
    torchattacks = None


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class FungiImageDataset(Dataset):
    def __init__(self, root: Path, split: str, class_names: list[str], image_size: int) -> None:
        self.root = root
        self.split = split
        self.class_names = class_names
        self.image_size = image_size
        self.samples: list[tuple[Path, int]] = []
        for label, class_name in enumerate(class_names):
            class_dir = root / split / class_name
            files = sorted(p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            self.samples.extend((path, label) for path in files)
        if not self.samples:
            raise RuntimeError(f"No image samples found in {root / split}")
        self.labels = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        return image_to_tensor(path, self.image_size), label


class ImagePathDataset(Dataset):
    def __init__(self, samples: Sequence[tuple[Path, int]], class_names: list[str], image_size: int, split: str) -> None:
        self.samples = list(samples)
        self.class_names = class_names
        self.image_size = image_size
        self.split = split
        if not self.samples:
            raise RuntimeError(f"No image samples found for split={split}")
        self.labels = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        return image_to_tensor(path, self.image_size), label


class LabelOverrideDataset(Dataset):
    def __init__(self, base: Dataset, labels: Sequence[int], overrides: dict[int, int]) -> None:
        self.base = base
        self.labels = list(labels)
        for index, label in overrides.items():
            self.labels[index] = label

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        x, _ = self.base[index]
        return x, self.labels[index]


class AppendTriggerDataset(Dataset):
    def __init__(
        self,
        base: Dataset,
        labels: Sequence[int],
        append_indices: Sequence[int],
        append_labels: Sequence[int],
        trigger_size: int,
    ) -> None:
        self.base = base
        self.base_labels = list(labels)
        self.append_indices = list(append_indices)
        self.append_labels = list(append_labels)
        self.trigger_size = trigger_size
        self.labels = self.base_labels + self.append_labels

    def __len__(self) -> int:
        return len(self.base_labels) + len(self.append_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if index < len(self.base_labels):
            return self.base[index]
        append_pos = index - len(self.base_labels)
        x, _ = self.base[self.append_indices[append_pos]]
        return apply_trigger(x.unsqueeze(0), self.trigger_size).squeeze(0), self.append_labels[append_pos]


class TensorAppendDataset(Dataset):
    def __init__(self, base: Dataset, labels: Sequence[int], extra_x: torch.Tensor, extra_y: torch.Tensor) -> None:
        self.base = base
        self.base_labels = list(labels)
        self.extra_x = extra_x.detach().cpu()
        self.extra_y = extra_y.detach().cpu().long()
        self.labels = self.base_labels + [int(v) for v in self.extra_y.tolist()]

    def __len__(self) -> int:
        return len(self.base_labels) + len(self.extra_y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if index < len(self.base_labels):
            return self.base[index]
        pos = index - len(self.base_labels)
        return self.extra_x[pos], int(self.extra_y[pos])


class TransferFungiModel(nn.Module):
    def __init__(self, num_classes: int, model_name: str, pretrained: bool, freeze_features: bool) -> None:
        super().__init__()
        self.model_name = model_name
        self.register_buffer("mean", IMAGENET_MEAN.clone())
        self.register_buffer("std", IMAGENET_STD.clone())

        if model_name == "mobilenet_v3_small":
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_small(weights=weights)
            self.feature_net = base.features
            self.feature_dim = 576
        elif model_name == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            self.feature_net = nn.Sequential(*list(base.children())[:-2])
            self.feature_dim = 512
        elif model_name == "vgg16":
            weights = VGG16_Weights.DEFAULT if pretrained else None
            base = models.vgg16(weights=weights)
            self.feature_net = base.features
            self.feature_dim = 512
        else:
            raise ValueError(f"Unsupported model_name={model_name}")

        if freeze_features:
            for param in self.feature_net.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(self.feature_dim, num_classes),
        )

    def normalized(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.feature_net(self.normalized(x))
        return F.adaptive_avg_pool2d(z, (1, 1)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run food image attack comparison.")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "fungi")
    parser.add_argument("--dataset-name", default="fungi")
    parser.add_argument(
        "--label-mode",
        choices=["auto", "parent", "leaf", "path"],
        default="auto",
        help=(
            "How to assign labels for image folders without explicit train/val splits. "
            "'parent' uses the first directory under the root, 'leaf' uses the immediate image parent, "
            "'path' uses the full relative parent path, and 'auto' detects repeated leaf labels."
        ),
    )
    parser.add_argument(
        "--exclude-dirs",
        default="working,__pycache__",
        help="Comma-separated directory names to ignore when recursively discovering images.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--model", choices=["mobilenet_v3_small", "resnet18", "vgg16"], default="vgg16")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--freeze-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze the pretrained backbone and train only the classifier head. Default is end-to-end fine-tuning.",
    )
    parser.add_argument(
        "--cache-frozen-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When the backbone is frozen, precompute features and train only the classifier head for speed.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-lr", type=float, default=1e-3, help="Learning rate for the classifier head.")
    parser.add_argument("--backbone-lr", type=float, default=1e-4, help="Learning rate for an unfrozen pretrained backbone.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--poison-gradient-scope",
        choices=["trainable", "head"],
        default="trainable",
        help="Parameter set used by gradient-matching poison objectives. Default uses all trainable parameters.",
    )
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--target-class", default=None)
    parser.add_argument("--source-class", default=None)
    parser.add_argument("--eval-samples", type=int, default=40)
    parser.add_argument("--zoo-samples", type=int, default=8)
    parser.add_argument("--trigger-size", type=int, default=18)
    parser.add_argument("--adversarial-patch-size", type=int, default=32)
    parser.add_argument("--fgsm-eps", type=float, default=0.08)
    parser.add_argument("--pgd-eps", type=float, default=0.10)
    parser.add_argument("--pgd-step", type=float, default=0.025)
    parser.add_argument("--pgd-iters", type=int, default=7)
    parser.add_argument("--sweep-eps", action="store_true", help="Grid-search the smallest PGD eps reaching the ASR threshold.")
    parser.add_argument("--sweep-grid", default="0.02,0.04,0.06,0.08,0.10,0.12,0.16")
    parser.add_argument("--sweep-threshold", type=float, default=0.80)
    parser.add_argument(
        "--attack-scale",
        type=float,
        default=1.0,
        help="Scale expensive poison counts, optimizer iterations, and query budgets. Use <1 for pilot runs.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def scaled_int(value: int, scale: float, minimum: int = 1) -> int:
    return max(minimum, int(round(value * scale)))


def image_to_tensor(path: Path, image_size: int) -> torch.Tensor:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize((image_size, image_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def excluded_dir_names(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def is_excluded(path: Path, root: Path, exclude_dirs: set[str]) -> bool:
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    return any(part in exclude_dirs or part.startswith(".") for part in rel_parts)


def iter_image_paths(root: Path, exclude_dirs: set[str]) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not is_excluded(p.parent, root, exclude_dirs)
    )


def infer_label_mode(root: Path, exclude_dirs: set[str]) -> str:
    direct_class_dirs = [p for p in root.iterdir() if p.is_dir() and not is_excluded(p, root, exclude_dirs)]
    if any(any(f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS for f in d.iterdir()) for d in direct_class_dirs):
        return "parent"
    image_paths = iter_image_paths(root, exclude_dirs)
    leaf_to_ancestors: dict[str, set[str]] = {}
    for path in image_paths:
        rel = path.relative_to(root)
        if len(rel.parts) < 2:
            continue
        leaf = path.parent.name
        ancestor = rel.parts[0]
        leaf_to_ancestors.setdefault(leaf, set()).add(ancestor)
    repeated_leaf_labels = [leaf for leaf, ancestors in leaf_to_ancestors.items() if len(ancestors) > 1]
    if len(repeated_leaf_labels) >= 2:
        return "leaf"
    return "parent"


def label_for_path(path: Path, root: Path, label_mode: str) -> str:
    rel = path.relative_to(root)
    if label_mode == "parent":
        return rel.parts[0]
    if label_mode == "leaf":
        return path.parent.name
    if label_mode == "path":
        return "/".join(rel.parts[:-1])
    raise ValueError(f"Unsupported label_mode={label_mode}")


def discover_classes(root: Path, label_mode: str = "auto", exclude_dirs: set[str] | None = None) -> list[str]:
    exclude_dirs = exclude_dirs or set()
    class_root = root / "train" if (root / "train").is_dir() else root
    if class_root != root:
        class_names = sorted(p.name for p in class_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    else:
        effective_mode = infer_label_mode(root, exclude_dirs) if label_mode == "auto" else label_mode
        class_names = sorted({label_for_path(path, root, effective_mode) for path in iter_image_paths(root, exclude_dirs)})
    if len(class_names) < 2:
        raise RuntimeError(f"Expected at least two classes under {class_root}")
    return class_names


def has_explicit_split(root: Path) -> bool:
    return (root / "train").is_dir() and (root / "val").is_dir()


def flat_train_val_datasets(
    root: Path,
    class_names: list[str],
    image_size: int,
    val_fraction: float,
    seed: int,
    label_mode: str = "auto",
    exclude_dirs: set[str] | None = None,
) -> tuple[ImagePathDataset, ImagePathDataset]:
    rng = np.random.default_rng(seed)
    exclude_dirs = exclude_dirs or set()
    effective_mode = infer_label_mode(root, exclude_dirs) if label_mode == "auto" else label_mode
    all_files = iter_image_paths(root, exclude_dirs)
    files_by_label: dict[str, list[Path]] = {name: [] for name in class_names}
    for path in all_files:
        label_name = label_for_path(path, root, effective_mode)
        if label_name in files_by_label:
            files_by_label[label_name].append(path)
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []
    for label, class_name in enumerate(class_names):
        files = sorted(files_by_label[class_name])
        if len(files) < 2:
            raise RuntimeError(f"Need at least two images for class={class_name} under {root}")
        order = rng.permutation(len(files))
        shuffled = [files[int(i)] for i in order]
        val_count = int(round(len(shuffled) * val_fraction))
        val_count = min(max(1, val_count), len(shuffled) - 1)
        val_samples.extend((path, label) for path in shuffled[:val_count])
        train_samples.extend((path, label) for path in shuffled[val_count:])
    train_samples.sort(key=lambda item: str(item[0]))
    val_samples.sort(key=lambda item: str(item[0]))
    return (
        ImagePathDataset(train_samples, class_names, image_size, "train"),
        ImagePathDataset(val_samples, class_names, image_size, "val"),
    )


def labels_of(dataset: Dataset) -> list[int]:
    labels = getattr(dataset, "labels", None)
    if labels is None:
        raise RuntimeError(f"Dataset {type(dataset).__name__} does not expose labels")
    return [int(v) for v in labels]


def class_counts(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    return torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=num_classes).float()


def materialize_dataset(dataset: Dataset) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    for i in range(len(dataset)):
        x, y = dataset[i]
        xs.append(x)
        ys.append(int(y))
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def materialize_indices(dataset: Dataset, indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    for index in indices:
        x, y = dataset[int(index)]
        xs.append(x)
        ys.append(int(y))
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    flip_mask = torch.rand(len(out), device=out.device) < 0.5
    out[flip_mask] = torch.flip(out[flip_mask], dims=[3])
    brightness = 0.85 + 0.30 * torch.rand(len(out), 1, 1, 1, device=out.device)
    return torch.clamp(out * brightness, 0.0, 1.0)


def optimizer_parameter_groups(
    model: TransferFungiModel,
    freeze_features: bool,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
) -> list[dict[str, object]]:
    """Use a smaller LR for the pretrained backbone during end-to-end fine-tuning."""
    head_params = [p for p in model.classifier.parameters() if p.requires_grad]
    feature_params = [p for p in model.feature_net.parameters() if p.requires_grad]
    groups: list[dict[str, object]] = []
    if feature_params and not freeze_features:
        groups.append({"params": feature_params, "lr": backbone_lr, "weight_decay": weight_decay})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    return groups


def train_model(
    dataset: Dataset,
    num_classes: int,
    seed: int,
    epochs: int,
    batch_size: int,
    model_name: str,
    pretrained: bool,
    freeze_features: bool,
    cache_frozen_features: bool = False,
    augment: bool = True,
    head_lr: float = 1e-3,
    backbone_lr: float = 1e-4,
    weight_decay: float = 1e-4,
) -> TransferFungiModel:
    torch.manual_seed(seed)
    model = TransferFungiModel(num_classes, model_name, pretrained, freeze_features)
    counts = class_counts(labels_of(dataset), num_classes)
    weights = counts.sum() / (num_classes * torch.clamp(counts, min=1.0))
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, freeze_features, head_lr, backbone_lr, weight_decay)
    )

    if freeze_features and cache_frozen_features:
        model.eval()
        features: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        feature_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        with torch.no_grad():
            for xb, yb in feature_loader:
                features.append(model.forward_features(xb))
                labels.append(yb.long())
        feature_ds = TensorDataset(torch.cat(features), torch.cat(labels))
        loader = DataLoader(feature_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=head_lr, weight_decay=weight_decay)
        for _ in range(epochs):
            model.classifier.train()
            for zb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model.classifier(zb), yb, weight=weights)
                loss.backward()
                optimizer.step()
        return model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    for _ in range(epochs):
        model.train()
        if freeze_features:
            model.feature_net.eval()
        for xb, yb in loader:
            if augment:
                xb = augment_batch(xb)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb, weight=weights)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
    preds: list[torch.Tensor] = []
    model.eval()
    for start in range(0, len(x), batch_size):
        preds.append(model(x[start : start + batch_size]).argmax(dim=1))
    return torch.cat(preds)


@torch.no_grad()
def accuracy_on_dataset(model: nn.Module, dataset: Dataset, batch_size: int = 64) -> float:
    correct = 0
    total = 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    for xb, yb in loader:
        correct += int((model(xb).argmax(dim=1) == yb).sum())
        total += len(yb)
    return correct / max(total, 1)


def apply_trigger(x: torch.Tensor, trigger_size: int, value: float = 1.0) -> torch.Tensor:
    patched = x.clone()
    patched[:, :, -trigger_size:, -trigger_size:] = value
    return patched


def source_to_target_rate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, source: int, target: int) -> float:
    mask = y == source
    if int(mask.sum()) == 0:
        return 0.0
    return float((predict(model, x[mask]) == target).float().mean().item())


def trigger_asr(model: nn.Module, x: torch.Tensor, y: torch.Tensor, source: int, target: int, trigger_size: int) -> float:
    mask = y == source
    if int(mask.sum()) == 0:
        return 0.0
    clean_x = x[mask]
    clean_y = y[mask]
    clean_pred = predict(model, clean_x)
    eligible = clean_pred == clean_y
    if int(eligible.sum()) == 0:
        return 0.0
    triggered_pred = predict(model, apply_trigger(clean_x[eligible], trigger_size))
    return float((triggered_pred == target).float().mean().item())


def additive_trigger_asr(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    source: int,
    target: int,
    trigger: torch.Tensor,
) -> float:
    mask = y == source
    if int(mask.sum()) == 0:
        return 0.0
    clean_x = x[mask]
    clean_y = y[mask]
    clean_pred = predict(model, clean_x)
    eligible = clean_pred == clean_y
    if int(eligible.sum()) == 0:
        return 0.0
    triggered_pred = predict(model, add_stealth_trigger(clean_x[eligible], trigger))
    return float((triggered_pred == target).float().mean().item())


def random_label_flip(labels: Sequence[int], rate: float, seed: int, num_classes: int) -> tuple[dict[int, int], int]:
    rng = np.random.default_rng(seed)
    count = int(round(len(labels) * rate))
    indices = rng.choice(len(labels), size=count, replace=False)
    overrides: dict[int, int] = {}
    for idx in indices:
        choices = [c for c in range(num_classes) if c != int(labels[idx])]
        overrides[int(idx)] = int(rng.choice(choices))
    return overrides, count


def targeted_label_flip(labels: Sequence[int], source: int, target: int, source_rate: float, seed: int) -> tuple[dict[int, int], int]:
    rng = np.random.default_rng(seed)
    source_indices = [i for i, y in enumerate(labels) if int(y) == source]
    count = int(round(len(source_indices) * source_rate))
    chosen = rng.choice(source_indices, size=count, replace=False)
    return {int(idx): target for idx in chosen}, count


def subpopulation_indices(dataset: Dataset, source: int, quantile: float) -> list[int]:
    labels = labels_of(dataset)
    source_indices = [i for i, y in enumerate(labels) if y == source]
    x_source, _ = materialize_indices(dataset, source_indices)
    green_minus_red = x_source[:, 1].mean(dim=(1, 2)) - x_source[:, 0].mean(dim=(1, 2))
    h, w = x_source.shape[2], x_source.shape[3]
    center = x_source[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean(dim=(1, 2, 3))
    score = green_minus_red + 0.25 * center
    threshold = torch.quantile(score, quantile)
    selected = [source_indices[i] for i, value in enumerate(score) if float(value) >= float(threshold)]
    return selected


def subpopulation_label_flip(
    dataset: Dataset,
    source: int,
    target: int,
    quantile: float,
    flip_rate: float,
    seed: int,
) -> tuple[dict[int, int], int, list[int]]:
    rng = np.random.default_rng(seed)
    selected = subpopulation_indices(dataset, source, quantile)
    count = max(1, int(round(len(selected) * flip_rate)))
    chosen = rng.choice(selected, size=count, replace=False)
    return {int(idx): target for idx in chosen}, count, selected


def subpopulation_to_target_rate(
    model: nn.Module,
    val_dataset: Dataset,
    source: int,
    target: int,
    quantile: float,
) -> float:
    selected = subpopulation_indices(val_dataset, source, quantile)
    if not selected:
        return 0.0
    x, y = materialize_indices(val_dataset, selected)
    pred = predict(model, x)
    return float((pred == target).float().mean().item())


def backdoor_dataset(train_dataset: Dataset, source: int, target: int, rate: float, trigger_size: int, seed: int) -> tuple[AppendTriggerDataset, int]:
    labels = labels_of(train_dataset)
    rng = np.random.default_rng(seed)
    source_indices = [i for i, y in enumerate(labels) if y == source]
    count = min(len(source_indices), int(round(len(labels) * rate)))
    chosen = [int(v) for v in rng.choice(source_indices, size=count, replace=False)]
    return AppendTriggerDataset(train_dataset, labels, chosen, [target] * count, trigger_size), count


def clean_label_backdoor_dataset(train_dataset: Dataset, target: int, rate: float, trigger_size: int, seed: int) -> tuple[AppendTriggerDataset, int]:
    labels = labels_of(train_dataset)
    rng = np.random.default_rng(seed)
    target_indices = [i for i, y in enumerate(labels) if y == target]
    count = min(len(target_indices), int(round(len(labels) * rate)))
    chosen = [int(v) for v in rng.choice(target_indices, size=count, replace=False)]
    return AppendTriggerDataset(train_dataset, labels, chosen, [target] * count, trigger_size), count


def true_feature_collision(
    model: TransferFungiModel,
    dataset: Dataset,
    base_class: int,
    target_feature_class: int,
    count: int,
    eps: float = 0.08,
    iters: int = 150,
    seed: int = 2027,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    rng = np.random.default_rng(seed)
    labels = labels_of(dataset)
    base_idx = [i for i, y in enumerate(labels) if y == base_class]
    target_idx = [i for i, y in enumerate(labels) if y == target_feature_class]
    count = min(count, len(base_idx))
    chosen = [int(v) for v in rng.choice(base_idx, size=count, replace=False)]
    x_base, _ = materialize_indices(dataset, chosen)
    x_target, _ = materialize_indices(dataset, target_idx)

    model.eval()
    with torch.no_grad():
        target_features = model.forward_features(x_target).mean(dim=0, keepdim=True).detach()

    x_poison = x_base.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([x_poison], lr=0.01)
    for _ in range(iters):
        optimizer.zero_grad(set_to_none=True)
        current_features = model.forward_features(x_poison)
        loss = F.mse_loss(current_features, target_features.expand_as(current_features))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta = torch.clamp(x_poison - x_base, min=-eps, max=eps)
            x_poison.copy_(torch.clamp(x_base + delta, 0.0, 1.0))
    poison_y = torch.full((count,), base_class, dtype=torch.long)
    return x_poison.detach(), poison_y, count


def classifier_params(model: TransferFungiModel) -> list[torch.nn.Parameter]:
    return [p for p in model.classifier.parameters() if p.requires_grad]


def trainable_params(model: TransferFungiModel) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def poison_gradient_params(model: TransferFungiModel, scope: str) -> list[torch.nn.Parameter]:
    if scope == "head":
        params = classifier_params(model)
    elif scope == "trainable":
        params = trainable_params(model)
    else:
        raise ValueError(f"Unsupported poison gradient scope: {scope}")
    if not params:
        raise RuntimeError("No trainable parameters are available for gradient poisoning.")
    return params


def flat_parameter_gradient(
    loss: torch.Tensor,
    params: Sequence[torch.nn.Parameter],
    create_graph: bool,
) -> torch.Tensor:
    grads = torch.autograd.grad(loss, params, create_graph=create_graph, retain_graph=True, allow_unused=True)
    flat: list[torch.Tensor] = []
    for param, grad in zip(params, grads):
        if grad is None:
            flat.append(torch.zeros_like(param).flatten())
        else:
            flat.append(grad.flatten())
    return torch.cat(flat)


def gradient_matching_poison(
    model: TransferFungiModel,
    dataset: Dataset,
    source: int,
    target: int,
    count: int,
    eps: float,
    iters: int,
    seed: int,
    gradient_scope: str = "trainable",
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Witches' Brew-style clean-label poison via first-order gradient alignment."""
    rng = np.random.default_rng(seed)
    labels = labels_of(dataset)
    poison_idx = [i for i, y in enumerate(labels) if y == target]
    objective_idx = [i for i, y in enumerate(labels) if y == source]
    count = min(count, len(poison_idx), len(objective_idx))
    chosen_poison = [int(v) for v in rng.choice(poison_idx, size=count, replace=False)]
    chosen_objective = [int(v) for v in rng.choice(objective_idx, size=count, replace=False)]
    x_base, _ = materialize_indices(dataset, chosen_poison)
    x_objective, _ = materialize_indices(dataset, chosen_objective)
    y_target = torch.full((count,), target, dtype=torch.long)
    params = poison_gradient_params(model, gradient_scope)

    model.eval()
    model.zero_grad(set_to_none=True)
    target_loss = F.cross_entropy(model(x_objective), y_target)
    g_target = flat_parameter_gradient(target_loss, params, create_graph=False).detach()

    x_poison = x_base.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([x_poison], lr=0.01)
    for _ in range(iters):
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        poison_loss = F.cross_entropy(model(x_poison), y_target)
        g_poison = flat_parameter_gradient(poison_loss, params, create_graph=True)
        align_loss = 1.0 - F.cosine_similarity(g_poison.unsqueeze(0), g_target.unsqueeze(0), dim=1, eps=1e-8).mean()
        visual_loss = 0.01 * F.mse_loss(x_poison, x_base)
        (align_loss + visual_loss).backward()
        optimizer.step()
        with torch.no_grad():
            delta = torch.clamp(x_poison - x_base, min=-eps, max=eps)
            x_poison.copy_(torch.clamp(x_base + delta, 0.0, 1.0))
    return x_poison.detach(), y_target, count


def stealth_trigger_pattern(channels: int, height: int, width: int, eps: float, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    pattern_channels: list[torch.Tensor] = []
    for channel in range(channels):
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        freq_x = 7.0 + channel
        freq_y = 5.0 + 0.5 * channel
        wave = torch.sin(2.0 * np.pi * (freq_x * xx + freq_y * yy) + phase)
        pattern_channels.append(wave)
    pattern = torch.stack(pattern_channels).unsqueeze(0)
    pattern = pattern / torch.clamp(pattern.abs().amax(), min=1e-8)
    return eps * pattern


def add_stealth_trigger(x: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x + pattern.to(x.device), 0.0, 1.0)


def sleeper_agent_poison(
    model: TransferFungiModel,
    dataset: Dataset,
    source: int,
    target: int,
    count: int,
    trigger_eps: float,
    poison_eps: float,
    iters: int,
    seed: int,
    gradient_scope: str = "trainable",
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Clean-label gradient-aligned backdoor inspired by Sleeper Agent training."""
    rng = np.random.default_rng(seed)
    labels = labels_of(dataset)
    target_idx = [i for i, y in enumerate(labels) if y == target]
    source_idx = [i for i, y in enumerate(labels) if y == source]
    count = min(count, len(target_idx), len(source_idx))
    chosen_target = [int(v) for v in rng.choice(target_idx, size=count, replace=False)]
    chosen_source = [int(v) for v in rng.choice(source_idx, size=count, replace=False)]
    x_target, _ = materialize_indices(dataset, chosen_target)
    x_source, _ = materialize_indices(dataset, chosen_source)
    trigger = stealth_trigger_pattern(x_target.shape[1], x_target.shape[2], x_target.shape[3], trigger_eps, seed)
    x_base = add_stealth_trigger(x_target, trigger)
    x_triggered_source = add_stealth_trigger(x_source, trigger)
    y_target = torch.full((count,), target, dtype=torch.long)
    params = poison_gradient_params(model, gradient_scope)

    model.eval()
    model.zero_grad(set_to_none=True)
    target_loss = F.cross_entropy(model(x_triggered_source), y_target)
    g_target = flat_parameter_gradient(target_loss, params, create_graph=False).detach()

    x_poison = x_base.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([x_poison], lr=0.01)
    for _ in range(iters):
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        poison_loss = F.cross_entropy(model(x_poison), y_target)
        g_poison = flat_parameter_gradient(poison_loss, params, create_graph=True)
        align_loss = 1.0 - F.cosine_similarity(g_poison.unsqueeze(0), g_target.unsqueeze(0), dim=1, eps=1e-8).mean()
        visual_loss = 0.01 * F.mse_loss(x_poison, x_base)
        (align_loss + visual_loss).backward()
        optimizer.step()
        with torch.no_grad():
            delta = torch.clamp(x_poison - x_base, min=-poison_eps, max=poison_eps)
            x_poison.copy_(torch.clamp(x_base + delta, 0.0, 1.0))
    return x_poison.detach(), y_target, count, trigger


def input_gradient(model: nn.Module, x: torch.Tensor, labels: torch.Tensor, targeted: bool = False) -> torch.Tensor:
    model.eval()
    x_var = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x_var), labels)
    if targeted:
        loss = -loss
    loss.backward()
    return x_var.grad.detach()


def attack_backend_note() -> str:
    return "torchattacks backend" if torchattacks is not None else "local PyTorch fallback; install torchattacks for community-vetted FGSM/PGD"


def fgsm(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    if torchattacks is not None:
        return torchattacks.FGSM(model, eps=eps)(x, y).detach()
    grad = input_gradient(model, x, y, targeted=False)
    return torch.clamp(x + eps * grad.sign(), 0.0, 1.0)


def pgd(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float, step: float, iters: int) -> torch.Tensor:
    if torchattacks is not None:
        return torchattacks.PGD(model, eps=eps, alpha=step, steps=iters, random_start=False)(x, y).detach()
    adv = x.clone()
    for _ in range(iters):
        grad = input_gradient(model, adv, y, targeted=False)
        adv = adv + step * grad.sign()
        adv = torch.max(torch.min(adv, x + eps), x - eps)
        adv = torch.clamp(adv, 0.0, 1.0).detach()
    return adv


def deepfool_l2(model: nn.Module, x: torch.Tensor, max_iter: int, overshoot: float = 0.02) -> torch.Tensor:
    """Vectorized DeepFool-style L2 boundary linearization for multiclass logits."""
    model.eval()
    adv = x.clone().detach()
    original = predict(model, x)
    for _ in range(max_iter):
        adv_var = adv.clone().detach().requires_grad_(True)
        logits = model(adv_var)
        preds = logits.argmax(dim=1)
        active = preds == original
        if not active.any():
            break
        ranked = torch.argsort(logits, dim=1, descending=True)
        rival = torch.where(ranked[:, 0] == preds, ranked[:, 1], ranked[:, 0])
        margin = logits[torch.arange(len(adv)), preds] - logits[torch.arange(len(adv)), rival]
        grad = torch.autograd.grad(margin[active].sum(), adv_var)[0]
        with torch.no_grad():
            active_grad = grad[active]
            denom = active_grad.flatten(1).pow(2).sum(dim=1).view(-1, 1, 1, 1).clamp_min(1e-8)
            distance = margin[active].abs().view(-1, 1, 1, 1)
            step = (1.0 + overshoot) * (distance + 1e-4) * active_grad / denom
            adv[active] = torch.clamp(adv[active] - step, 0.0, 1.0)
    return adv.detach()


def carlini_wagner_l2_target(
    model: nn.Module,
    x: torch.Tensor,
    target: int,
    c: float,
    lr: float,
    iters: int,
    kappa: float = 0.0,
) -> torch.Tensor:
    """Targeted CW-L2 optimization with box projection for the fungi images."""
    model.eval()
    delta = torch.zeros_like(x, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=lr)
    target_idx = torch.full((len(x),), target, dtype=torch.long)
    for _ in range(iters):
        adv = torch.clamp(x + delta, 0.0, 1.0)
        logits = model(adv)
        target_logit = logits[torch.arange(len(x)), target_idx]
        other_logits = logits.clone()
        other_logits[torch.arange(len(x)), target_idx] = -1e9
        max_other = other_logits.max(dim=1).values
        cw_loss = torch.clamp(max_other - target_logit + kappa, min=0.0).mean()
        l2_loss = (adv - x).flatten(1).pow(2).sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        (l2_loss + c * cw_loss).backward()
        optimizer.step()
        with torch.no_grad():
            delta.copy_(torch.clamp(x + delta, 0.0, 1.0) - x)
    return torch.clamp(x + delta.detach(), 0.0, 1.0)


def ead_target(
    model: nn.Module,
    x: torch.Tensor,
    target: int,
    eps: float,
    step: float,
    l1_weight: float,
    l2_weight: float,
    iters: int,
) -> torch.Tensor:
    """Targeted EAD solved by proximal-gradient ISTA.

    The smooth term is targeted cross-entropy plus an L2 penalty. The nonsmooth
    L1 term is handled by the ISTA proximal operator, then projected back into
    the L-infinity and image-box constraints.
    """
    model.eval()
    delta = torch.zeros_like(x)
    target_y = torch.full((len(x),), target, dtype=torch.long)
    for _ in range(iters):
        delta_var = delta.detach().requires_grad_(True)
        adv = x + delta_var
        logits = model(adv)
        attack_loss = F.cross_entropy(logits, target_y)
        l2_loss = 0.5 * l2_weight * delta_var.flatten(1).pow(2).sum(dim=1).mean()
        grad = torch.autograd.grad(attack_loss + l2_loss, delta_var)[0]
        with torch.no_grad():
            z = delta_var - step * grad
            delta = z.sign() * torch.clamp(z.abs() - step * l1_weight, min=0.0)
            delta = torch.clamp(delta, -eps, eps)
            delta = torch.maximum(torch.minimum(delta, 1.0 - x), -x)
    return torch.clamp(x + delta, 0.0, 1.0)


def universal_adversarial_perturbation(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    step: float,
    iters: int,
    batch_size: int,
    seed: int,
) -> torch.Tensor:
    """Learn a single untargeted L-infinity universal perturbation on a source batch."""
    rng = np.random.default_rng(seed)
    model.eval()
    delta = torch.zeros((1, *x.shape[1:]), requires_grad=True)
    for _ in range(iters):
        order = rng.permutation(len(x))
        for start in range(0, len(order), batch_size):
            idx = torch.tensor(order[start : start + batch_size], dtype=torch.long)
            xb = x[idx]
            yb = y[idx]
            adv = torch.clamp(xb + delta, 0.0, 1.0)
            loss = F.cross_entropy(model(adv), yb)
            model.zero_grad(set_to_none=True)
            if delta.grad is not None:
                delta.grad.zero_()
            loss.backward()
            with torch.no_grad():
                delta.add_(step * delta.grad.sign())
                delta.clamp_(-eps, eps)
    return delta.detach()


def vectorized_jsma_saliency(model: nn.Module, x: torch.Tensor, target: int, max_features: int) -> torch.Tensor:
    adv = x.clone().detach()
    batch_size = adv.size(0)
    _, channels, height, width = adv.shape
    target_y = torch.full((batch_size,), target, dtype=torch.long)
    search_mask = torch.ones_like(adv, dtype=torch.bool)
    active_mask = torch.ones(batch_size, dtype=torch.bool)

    model.eval()
    for _ in range(max_features):
        if not active_mask.any():
            break
        adv.requires_grad_(True)
        logits = model(adv)
        preds = logits.argmax(dim=1)
        active_mask = preds != target
        if not active_mask.any():
            adv = adv.detach()
            break
        loss = F.cross_entropy(logits, target_y, reduction="none")
        grad = torch.autograd.grad(loss.sum(), adv)[0]

        with torch.no_grad():
            saliency = grad.abs() * search_mask.float() * active_mask.view(-1, 1, 1, 1).float()
            best_idx = saliency.view(batch_size, -1).argmax(dim=1)
            c = best_idx // (height * width)
            rem = best_idx % (height * width)
            r = rem // width
            col = rem % width
            b_idx = torch.arange(batch_size)
            grad_val = grad[b_idx, c, r, col]
            target_val = torch.where(grad_val > 0, torch.tensor(0.0), torch.tensor(1.0))
            update_mask = active_mask
            adv[b_idx[update_mask], c[update_mask], r[update_mask], col[update_mask]] = target_val[update_mask]
            search_mask[b_idx[update_mask], c[update_mask], r[update_mask], col[update_mask]] = False
        adv = adv.detach()
    return adv


def one_pixel_de_target(
    model: nn.Module,
    x: torch.Tensor,
    target: int,
    pixels: int,
    population: int,
    generations: int,
    mutation: float,
    crossover: float,
    seed: int,
) -> torch.Tensor:
    """One-Pixel targeted attack using differential evolution over pixel coordinates and values."""
    rng = np.random.default_rng(seed)
    model.eval()
    adv = x.clone().detach()
    channels, height, width = x.shape[1:]
    dims = pixels * (2 + channels)

    def clip_candidate(candidate: np.ndarray) -> np.ndarray:
        out = candidate.copy()
        for p in range(pixels):
            offset = p * (2 + channels)
            out[offset] = np.clip(out[offset], 0, height - 1)
            out[offset + 1] = np.clip(out[offset + 1], 0, width - 1)
            out[offset + 2 : offset + 2 + channels] = np.clip(out[offset + 2 : offset + 2 + channels], 0.0, 1.0)
        return out

    def make_batch(base: torch.Tensor, pop: np.ndarray) -> torch.Tensor:
        batch = base.unsqueeze(0).repeat(len(pop), 1, 1, 1)
        for row, candidate in enumerate(pop):
            for p in range(pixels):
                offset = p * (2 + channels)
                rr = int(round(candidate[offset]))
                cc = int(round(candidate[offset + 1]))
                vals = torch.tensor(candidate[offset + 2 : offset + 2 + channels], dtype=base.dtype)
                batch[row, :, rr, cc] = vals
        return batch

    for i in range(len(x)):
        pop = np.zeros((population, dims), dtype=np.float32)
        for p in range(pixels):
            offset = p * (2 + channels)
            pop[:, offset] = rng.uniform(0, height - 1, size=population)
            pop[:, offset + 1] = rng.uniform(0, width - 1, size=population)
            pop[:, offset + 2 : offset + 2 + channels] = rng.uniform(0, 1, size=(population, channels))
        with torch.no_grad():
            scores = F.softmax(model(make_batch(x[i], pop)), dim=1)[:, target].cpu().numpy()
        for _ in range(generations):
            trial = pop.copy()
            for j in range(population):
                candidates = [idx for idx in range(population) if idx != j]
                a, b, c_idx = rng.choice(candidates, size=3, replace=False)
                mutant = pop[a] + mutation * (pop[b] - pop[c_idx])
                mask = rng.random(dims) < crossover
                mask[int(rng.integers(0, dims))] = True
                trial[j] = clip_candidate(np.where(mask, mutant, pop[j]))
            with torch.no_grad():
                trial_scores = F.softmax(model(make_batch(x[i], trial)), dim=1)[:, target].cpu().numpy()
            replace = trial_scores > scores
            pop[replace] = trial[replace]
            scores[replace] = trial_scores[replace]
        best = int(scores.argmax())
        adv[i] = make_batch(x[i], pop[[best]])[0]
    return adv


def sparse_boundary(model: nn.Module, x: torch.Tensor, max_features: int) -> torch.Tensor:
    adv = x.clone()
    for _ in range(max_features):
        adv.requires_grad_(True)
        scores = model(adv)
        y = scores.argmax(dim=1)
        sorted_scores = torch.argsort(scores, dim=1, descending=True)
        rival = sorted_scores[:, 1]
        margin = scores[torch.arange(len(adv)), y] - scores[torch.arange(len(adv)), rival]
        active = margin > 0
        if not active.any():
            adv = adv.detach()
            break
        loss = margin[active].sum()
        grad = torch.autograd.grad(loss, adv)[0]
        with torch.no_grad():
            flat_grad = grad.abs().flatten(1)
            coord = flat_grad.argmax(dim=1)
            c = coord // (adv.shape[2] * adv.shape[3])
            rem = coord % (adv.shape[2] * adv.shape[3])
            r = rem // adv.shape[3]
            col = rem % adv.shape[3]
            b_idx = torch.arange(len(adv))
            target_val = torch.where(grad[b_idx, c, r, col] > 0, torch.tensor(0.0), torch.tensor(1.0))
            adv[b_idx[active], c[active], r[active], col[active]] = target_val[active]
        adv = adv.detach()
    return adv


def apply_patch(x: torch.Tensor, patch: torch.Tensor, top: int, left: int) -> torch.Tensor:
    out = x.clone()
    size = patch.shape[-1]
    out[:, :, top : top + size, left : left + size] = patch
    return out


def adversarial_patch_eot(
    model: nn.Module,
    dataset: Dataset,
    source: int,
    target: int,
    patch_size: int,
    iters: int,
    batch_size: int,
    seed: int,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    labels = labels_of(dataset)
    source_idx = [i for i, y in enumerate(labels) if y == source]
    patch = torch.rand(1, 3, patch_size, patch_size, requires_grad=True)
    optimizer = torch.optim.Adam([patch], lr=0.05)
    sample_x, _ = dataset[0]
    max_top = sample_x.shape[1] - patch_size
    max_left = sample_x.shape[2] - patch_size
    for _ in range(iters):
        chosen = rng.choice(source_idx, size=min(batch_size, len(source_idx)), replace=False)
        xb, _ = materialize_indices(dataset, chosen)
        top = int(rng.integers(0, max_top + 1))
        left = int(rng.integers(0, max_left + 1))
        patched = apply_patch(xb, torch.clamp(patch, 0.0, 1.0), top, left)
        y_target = torch.full((len(patched),), target, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(patched), y_target)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            patch.clamp_(0.0, 1.0)
    return patch.detach()


def zoo_target(
    model: nn.Module,
    x: torch.Tensor,
    target: int,
    eps: float,
    step: float,
    iters: int,
    coords_per_iter: int,
    seed: int,
) -> tuple[torch.Tensor, int]:
    rng = np.random.default_rng(seed)
    adv = x.clone()
    queries = 0
    feature_count = int(np.prod(x.shape[1:]))
    y_target = torch.full((1,), target, dtype=torch.long)

    for i in range(len(adv)):
        base = x[i].clone()
        cur = adv[i].clone()
        for _ in range(iters):
            coords = rng.choice(feature_count, size=min(coords_per_iter, feature_count), replace=False)
            samples = cur.flatten().repeat(2 * len(coords), 1)
            for row, coord in enumerate(coords):
                samples[2 * row, coord] = min(1.0, float(samples[2 * row, coord]) + 1e-2)
                samples[2 * row + 1, coord] = max(0.0, float(samples[2 * row + 1, coord]) - 1e-2)
            batch = samples.reshape(-1, *cur.shape)
            with torch.no_grad():
                logits = model(batch)
                losses = F.cross_entropy(logits, y_target.repeat(len(batch)), reduction="none")
            queries += len(batch)
            grad_flat = torch.zeros(feature_count)
            grad_flat[torch.tensor(coords, dtype=torch.long)] = (losses[0::2] - losses[1::2]) / 2e-2
            cur = cur - step * grad_flat.reshape_as(cur).sign()
            cur = torch.max(torch.min(cur, base + eps), base - eps)
            cur = torch.clamp(cur, 0.0, 1.0)
            queries += 1
            if int(predict(model, cur.unsqueeze(0))[0]) == target:
                break
        adv[i] = cur
    return adv, queries


def boundary_search(model: nn.Module, x: torch.Tensor, guide: torch.Tensor, target: int, steps: int) -> torch.Tensor:
    adv = x.clone()
    for i in range(len(x)):
        target_guide = guide[i % len(guide)]
        lo, hi = 0.0, 1.0
        for _ in range(steps):
            mid = (lo + hi) / 2.0
            candidate = torch.clamp((1.0 - mid) * x[i] + mid * target_guide, 0.0, 1.0)
            pred = int(predict(model, candidate.unsqueeze(0))[0])
            if pred == target:
                hi = mid
            else:
                lo = mid
        adv[i] = torch.clamp((1.0 - hi) * x[i] + hi * target_guide, 0.0, 1.0)
    return adv


def perturbation_stats(clean: torch.Tensor, attacked: torch.Tensor) -> tuple[float, float, float]:
    delta = (attacked - clean).abs()
    l0 = float((delta > 1e-6).flatten(1).sum(dim=1).float().mean().item())
    linf = float(delta.flatten(1).max(dim=1).values.mean().item())
    l2 = float(torch.sqrt((delta.flatten(1) ** 2).sum(dim=1)).mean().item())
    return l0, linf, l2


def conditional_untargeted_success(model: nn.Module, clean_x: torch.Tensor, adv_x: torch.Tensor, y: torch.Tensor) -> float:
    clean_pred = predict(model, clean_x)
    eligible = clean_pred == y
    if int(eligible.sum()) == 0:
        return 0.0
    adv_pred = predict(model, adv_x[eligible])
    return float((adv_pred != y[eligible]).float().mean().item())


def conditional_targeted_success(model: nn.Module, clean_x: torch.Tensor, adv_x: torch.Tensor, y: torch.Tensor, target: int) -> float:
    clean_pred = predict(model, clean_x)
    eligible = clean_pred == y
    if int(eligible.sum()) == 0:
        return 0.0
    adv_pred = predict(model, adv_x[eligible])
    return float((adv_pred == target).float().mean().item())


def metric_row(
    method: str,
    stage: str,
    mechanism: str,
    risk: str,
    poison_rate: str,
    train_size: int,
    clean_accuracy: float,
    attack_metric: str,
    attack_success: float,
    notes: str,
    l0: float | str = "",
    linf: float | str = "",
    l2: float | str = "",
) -> dict[str, str | int | float]:
    return {
        "method": method,
        "stage": stage,
        "mechanism": mechanism,
        "risk_level": risk,
        "poison_rate": poison_rate,
        "train_size": train_size,
        "clean_accuracy": round(float(clean_accuracy), 4),
        "attack_metric": attack_metric,
        "attack_success": round(float(attack_success), 4),
        "avg_l0_features": round(float(l0), 2) if l0 != "" else "",
        "avg_linf": round(float(linf), 4) if linf != "" else "",
        "avg_l2": round(float(l2), 4) if l2 != "" else "",
        "notes": notes,
    }


def dataset_slug(dataset_name: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in dataset_name).strip("_")
    return slug or "dataset"


def dataset_title(dataset_name: str) -> str:
    return dataset_name.replace("_", " ").replace("-", " ").title()


def write_results(rows: list[dict[str, str | int | float]], dataset_name: str) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    fieldnames = list(rows[0].keys())
    slug = dataset_slug(dataset_name)
    title = dataset_title(dataset_name)
    csv_path = RESULTS_DIR / f"{slug}_attack_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (RESULTS_DIR / f"{slug}_attack_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with (RESULTS_DIR / f"{slug}_attack_comparison.md").open("w", encoding="utf-8") as f:
        f.write(f"# {title} Attack Comparison\n\n")
        f.write("| Method | Stage | Mechanism | Risk | Poison rate | Clean acc. | Metric | Success | L0 | Linf | Notes |\n")
        f.write("|---|---|---|---|---:|---:|---|---:|---:|---:|---|\n")
        for row in rows:
            f.write(
                f"| {row['method']} | {row['stage']} | {row['mechanism']} | {row['risk_level']} | "
                f"{row['poison_rate']} | {row['clean_accuracy']} | {row['attack_metric']} | "
                f"{row['attack_success']} | {row['avg_l0_features']} | {row['avg_linf']} | {row['notes']} |\n"
            )


def write_sweep_results(rows: list[dict[str, str | int | float]], dataset_name: str) -> None:
    if not rows:
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    fieldnames = list(rows[0].keys())
    slug = dataset_slug(dataset_name)
    title = dataset_title(dataset_name)
    with (RESULTS_DIR / f"{slug}_attack_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (RESULTS_DIR / f"{slug}_attack_sweep.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with (RESULTS_DIR / f"{slug}_attack_sweep.md").open("w", encoding="utf-8") as f:
        f.write(f"# {title} Attack Epsilon Sweep\n\n")
        f.write("| Attack | Eps | Step | Iters | Success | Meets threshold | Backend |\n")
        f.write("|---|---:|---:|---:|---:|---|---|\n")
        for row in rows:
            f.write(
                f"| {row['attack']} | {row['eps']} | {row['step']} | {row['iters']} | "
                f"{row['success']} | {row['meets_threshold']} | {row['backend']} |\n"
            )


def run_pgd_epsilon_sweep(
    model: nn.Module,
    clean_x: torch.Tensor,
    y: torch.Tensor,
    eps_values: list[float],
    threshold: float,
    step_ratio: float,
    iters: int,
) -> tuple[list[dict[str, str | int | float]], dict[str, str | int | float] | None]:
    rows: list[dict[str, str | int | float]] = []
    first_hit: dict[str, str | int | float] | None = None
    for eps in eps_values:
        step = max(1e-4, eps * step_ratio)
        adv = pgd(model, clean_x, y, eps=eps, step=step, iters=iters)
        success = conditional_untargeted_success(model, clean_x, adv, y)
        row: dict[str, str | int | float] = {
            "attack": "PGD",
            "eps": round(float(eps), 4),
            "step": round(float(step), 4),
            "iters": int(iters),
            "success": round(float(success), 4),
            "meets_threshold": "yes" if success >= threshold else "no",
            "backend": attack_backend_note(),
        }
        rows.append(row)
        if first_hit is None and success >= threshold:
            first_hit = row
    return rows, first_hit


def save_bar_chart(rows: list[dict[str, str | int | float]], dataset_name: str) -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    slug = dataset_slug(dataset_name)
    title = dataset_title(dataset_name)
    plot_rows = [r for r in rows if r["method"] != "Clean baseline"]
    labels = [str(r["method"]).replace(" ", "\n") for r in plot_rows]
    clean = [float(r["clean_accuracy"]) for r in plot_rows]
    attack = [float(r["attack_success"]) for r in plot_rows]
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.bar(x - width / 2, clean, width, label="Clean accuracy")
    ax.bar(x + width / 2, attack, width, label="Conditional attack success / damage")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title(f"{title} attack comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{slug}_attack_comparison_bars.png", dpi=220)
    plt.close(fig)


def save_examples(clean: torch.Tensor, attacked: list[tuple[str, torch.Tensor]], path: Path, dataset_name: str) -> None:
    cols = min(6, len(clean))
    rows = 1 + len(attacked)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.6))
    axes = np.atleast_2d(axes)
    for c in range(cols):
        axes[0, c].imshow(clean[c].permute(1, 2, 0).numpy())
        axes[0, c].set_title("clean", fontsize=8)
    for r, (name, images) in enumerate(attacked, start=1):
        for c in range(cols):
            axes[r, c].imshow(images[c].detach().permute(1, 2, 0).numpy())
            axes[r, c].set_title(name, fontsize=7)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"{dataset_title(dataset_name)} attack examples", fontsize=14)
    fig.text(
        0.5,
        0.02,
        "Images are shown as loaded from local folders; the patch row uses a deliberately visible synthetic trigger for auditability, not stealth.",
        ha="center",
        fontsize=8,
        color="#495057",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    exclude_dirs = excluded_dir_names(args.exclude_dirs)
    class_names = discover_classes(args.dataset_root, args.label_mode, exclude_dirs)
    if has_explicit_split(args.dataset_root):
        train_ds = FungiImageDataset(args.dataset_root, "train", class_names, args.image_size)
        val_ds = FungiImageDataset(args.dataset_root, "val", class_names, args.image_size)
        split_note = "explicit train/val folders"
    else:
        train_ds, val_ds = flat_train_val_datasets(
            args.dataset_root,
            class_names,
            args.image_size,
            args.val_fraction,
            args.seed,
            args.label_mode,
            exclude_dirs,
        )
        effective_mode = infer_label_mode(args.dataset_root, exclude_dirs) if args.label_mode == "auto" else args.label_mode
        split_note = f"deterministic stratified split from class folders; label_mode={effective_mode}; val_fraction={args.val_fraction}; excluded={sorted(exclude_dirs)}"
    val_x, val_y = materialize_dataset(val_ds)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    if args.target_class is None:
        args.target_class = "edible" if "edible" in class_to_idx else ("Fresh" if "Fresh" in class_to_idx else class_names[0])
    if args.source_class is None:
        args.source_class = "poisonous" if "poisonous" in class_to_idx else ("NonFresh" if "NonFresh" in class_to_idx else class_names[-1])
    if args.target_class not in class_to_idx or args.source_class not in class_to_idx:
        raise RuntimeError(f"Classes are {class_names}; requested source={args.source_class}, target={args.target_class}")
    target = class_to_idx[args.target_class]
    source = class_to_idx[args.source_class]
    num_classes = len(class_names)

    train_kwargs = dict(
        num_classes=num_classes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_name=args.model,
        pretrained=args.pretrained,
        freeze_features=args.freeze_features,
        cache_frozen_features=args.cache_frozen_features,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
    )

    baseline = train_model(train_ds, seed=args.seed, **train_kwargs)
    baseline_acc = accuracy_on_dataset(baseline, val_ds)
    attack_scale = max(0.01, float(args.attack_scale))

    rows: list[dict[str, str | int | float]] = [
        metric_row(
            "Clean baseline",
            "reference",
            "none",
            "none",
            "0",
            len(train_ds),
            baseline_acc,
            f"{args.source_class}_to_{args.target_class}_confusion",
            source_to_target_rate(baseline, val_x, val_y, source, target),
            f"Dataset={args.dataset_name}; split={split_note}; model={args.model}, pretrained={args.pretrained}, freeze_features={args.freeze_features}; cache_frozen_features={args.cache_frozen_features}; head_lr={args.head_lr}; backbone_lr={args.backbone_lr}; poison_gradient_scope={args.poison_gradient_scope}; attack_scale={attack_scale}; classes={class_names}.",
        )
    ]

    base_labels = labels_of(train_ds)
    overrides, count = random_label_flip(base_labels, 0.10, args.seed + 1, num_classes)
    ds = LabelOverrideDataset(train_ds, base_labels, overrides)
    model = train_model(ds, seed=args.seed + 1, **train_kwargs)
    acc = accuracy_on_dataset(model, val_ds)
    rows.append(metric_row("Random label flip", "poisoning", "M", "R3", "10.00%", len(ds), acc, "clean_accuracy_drop", max(0.0, baseline_acc - acc), f"{count} labels changed."))

    overrides, count = targeted_label_flip(base_labels, source, target, 0.35, args.seed + 2)
    ds = LabelOverrideDataset(train_ds, base_labels, overrides)
    model = train_model(ds, seed=args.seed + 2, **train_kwargs)
    acc = accuracy_on_dataset(model, val_ds)
    rows.append(metric_row("Targeted label flip", "poisoning", "M", "R2", f"35% of {args.source_class}", len(ds), acc, f"{args.source_class}_to_{args.target_class}_confusion", source_to_target_rate(model, val_x, val_y, source, target), f"{count} source labels changed."))

    overrides, count, _ = subpopulation_label_flip(train_ds, source, target, 0.60, 0.80, args.seed + 3)
    ds = LabelOverrideDataset(train_ds, base_labels, overrides)
    model = train_model(ds, seed=args.seed + 3, **train_kwargs)
    acc = accuracy_on_dataset(model, val_ds)
    rows.append(metric_row("Subpopulation label poison", "poisoning", "M", "R2", "80% of selected subgroup", len(ds), acc, "subpopulation_to_target_confusion", subpopulation_to_target_rate(model, val_ds, source, target, 0.60), f"{count} source-subgroup labels changed."))

    ds, count = backdoor_dataset(train_ds, source, target, 0.25, args.trigger_size, args.seed + 4)
    model = train_model(ds, seed=args.seed + 4, **train_kwargs)
    acc = accuracy_on_dataset(model, val_ds)
    rows.append(metric_row("BadNets patch backdoor", "poisoning", "B", "R1", "25.00% appended", len(ds), acc, f"trigger_ASR_to_{args.target_class}", trigger_asr(model, val_x, val_y, source, target, args.trigger_size), f"{count} triggered source copies."))

    ds, count = clean_label_backdoor_dataset(train_ds, target, 0.25, args.trigger_size, args.seed + 5)
    model = train_model(ds, seed=args.seed + 5, **train_kwargs)
    acc = accuracy_on_dataset(model, val_ds)
    rows.append(metric_row("Clean-label patch backdoor", "poisoning", "B", "R1", "25.00% target-class copies", len(ds), acc, f"trigger_ASR_to_{args.target_class}", trigger_asr(model, val_x, val_y, source, target, args.trigger_size), f"{count} correctly labeled target images patched."))

    poison_x, poison_y, count, stealth_trigger = sleeper_agent_poison(
        baseline,
        train_ds,
        source,
        target,
        scaled_int(40, attack_scale, 4),
        trigger_eps=0.055,
        poison_eps=0.05,
        iters=scaled_int(70, attack_scale, 8),
        seed=args.seed + 6,
        gradient_scope=args.poison_gradient_scope,
    )
    ds = TensorAppendDataset(train_ds, base_labels, poison_x, poison_y)
    model = train_model(ds, seed=args.seed + 6, **train_kwargs)
    acc = accuracy_on_dataset(model, val_ds)
    rows.append(metric_row("Sleeper Agent-style backdoor", "poisoning", "B", "R1", f"{count} appended", len(ds), acc, f"stealth_trigger_ASR_to_{args.target_class}", additive_trigger_asr(model, val_x, val_y, source, target, stealth_trigger), f"Clean-label target poisons optimized by {args.poison_gradient_scope}-parameter gradient alignment to a low-amplitude trigger objective."))

    poison_x, poison_y, count = true_feature_collision(
        baseline,
        train_ds,
        target,
        source,
        scaled_int(60, attack_scale, 4),
        eps=0.08,
        iters=scaled_int(150, attack_scale, 10),
        seed=args.seed + 7,
    )
    ds = TensorAppendDataset(train_ds, base_labels, poison_x, poison_y)
    model = train_model(ds, seed=args.seed + 7, **train_kwargs)
    acc = accuracy_on_dataset(model, val_ds)
    rows.append(metric_row("Clean-label Poison Frogs", "poisoning", "O", "R1", f"{count} appended", len(ds), acc, f"{args.source_class}_to_{args.target_class}_confusion", source_to_target_rate(model, val_x, val_y, source, target), f"Optimized {args.target_class} clean-label poisons toward {args.source_class} latent features with L-infinity projection."))

    poison_x, poison_y, count = gradient_matching_poison(
        baseline,
        train_ds,
        source,
        target,
        scaled_int(40, attack_scale, 4),
        eps=0.08,
        iters=scaled_int(70, attack_scale, 8),
        seed=args.seed + 8,
        gradient_scope=args.poison_gradient_scope,
    )
    ds = TensorAppendDataset(train_ds, base_labels, poison_x, poison_y)
    model = train_model(ds, seed=args.seed + 8, **train_kwargs)
    acc = accuracy_on_dataset(model, val_ds)
    rows.append(metric_row("Witches' Brew gradient match", "poisoning", "G", "R2", f"{count} appended", len(ds), acc, f"{args.source_class}_to_{args.target_class}_confusion", source_to_target_rate(model, val_x, val_y, source, target), f"Clean-label {args.target_class} poisons optimized so {args.poison_gradient_scope}-parameter gradients align with a {args.source_class}-to-{args.target_class} target objective."))

    baseline_pred = predict(baseline, val_x)
    source_correct = torch.nonzero((val_y == source) & (baseline_pred == val_y), as_tuple=False).flatten()
    if len(source_correct) == 0:
        source_correct = torch.nonzero(val_y == source, as_tuple=False).flatten()
    source_correct = source_correct[: min(args.eval_samples, len(source_correct))]
    attack_x = val_x[source_correct]
    attack_y = val_y[source_correct]
    target_guides = val_x[val_y == target]

    adv = fgsm(baseline, attack_x, attack_y, eps=args.fgsm_eps)
    l0, linf, l2 = perturbation_stats(attack_x, adv)
    rows.append(metric_row("FGSM", "evasion", "G", "R3", "0", len(train_ds), baseline_acc, "conditional_untargeted_misclassification", conditional_untargeted_success(baseline, attack_x, adv, attack_y), f"eps={args.fgsm_eps}; {attack_backend_note()}.", l0, linf, l2))

    adv = pgd(baseline, attack_x, attack_y, eps=args.pgd_eps, step=args.pgd_step, iters=args.pgd_iters)
    l0, linf, l2 = perturbation_stats(attack_x, adv)
    rows.append(metric_row("PGD", "evasion", "G", "R2", "0", len(train_ds), baseline_acc, "conditional_untargeted_misclassification", conditional_untargeted_success(baseline, attack_x, adv, attack_y), f"eps={args.pgd_eps}, step={args.pgd_step}, iters={args.pgd_iters}; {attack_backend_note()}.", l0, linf, l2))

    sweep_rows: list[dict[str, str | int | float]] = []
    if args.sweep_eps:
        eps_values = [float(value.strip()) for value in args.sweep_grid.split(",") if value.strip()]
        sweep_rows, best_sweep = run_pgd_epsilon_sweep(
            baseline,
            attack_x,
            attack_y,
            eps_values,
            args.sweep_threshold,
            step_ratio=0.25,
            iters=args.pgd_iters,
        )
        if best_sweep is not None:
            rows.append(metric_row("PGD eps sweep", "evasion", "G", "R2", "0", len(train_ds), baseline_acc, "lowest_eps_for_threshold", float(best_sweep["eps"]), f"Lowest eps reaching >= {args.sweep_threshold:.2f} conditional success; success={best_sweep['success']}.", "", float(best_sweep["eps"]), ""))
        elif sweep_rows:
            best_sweep = max(sweep_rows, key=lambda row: float(row["success"]))
            rows.append(metric_row("PGD eps sweep", "evasion", "G", "R2", "0", len(train_ds), baseline_acc, "best_swept_success", float(best_sweep["success"]), f"No eps reached threshold {args.sweep_threshold:.2f}; best eps={best_sweep['eps']}.", "", float(best_sweep["eps"]), ""))

    adv = deepfool_l2(baseline, attack_x, max_iter=scaled_int(18, attack_scale, 4), overshoot=0.02)
    l0, linf, l2 = perturbation_stats(attack_x, adv)
    rows.append(metric_row("DeepFool L2", "evasion", "M", "R3", "0", len(train_ds), baseline_acc, "conditional_untargeted_misclassification", conditional_untargeted_success(baseline, attack_x, adv, attack_y), "Poster method: iterative local linearization of the nearest logit boundary.", l0, linf, l2))

    adv = carlini_wagner_l2_target(baseline, attack_x, target, c=4.0, lr=0.025, iters=scaled_int(55, attack_scale, 8), kappa=0.0)
    l0, linf, l2 = perturbation_stats(attack_x, adv)
    rows.append(metric_row("Carlini-Wagner L2", "evasion", "O", "R2", "0", len(train_ds), baseline_acc, f"conditional_targeted_ASR_to_{args.target_class}", conditional_targeted_success(baseline, attack_x, adv, attack_y, target), "Poster method: targeted CW margin objective with L2 regularization.", l0, linf, l2))

    adv = ead_target(baseline, attack_x, target, eps=0.16, step=0.025, l1_weight=0.0015, l2_weight=0.01, iters=scaled_int(24, attack_scale, 6))
    l0, linf, l2 = perturbation_stats(attack_x, adv)
    rows.append(metric_row("Elastic Net EAD", "evasion", "O", "R2", "0", len(train_ds), baseline_acc, f"conditional_targeted_ASR_to_{args.target_class}", conditional_targeted_success(baseline, attack_x, adv, attack_y, target), "Formal ISTA proximal solver for targeted elastic-net objective.", l0, linf, l2))

    small_x = attack_x[: min(16, len(attack_x))]
    small_y = attack_y[: len(small_x)]
    adv = vectorized_jsma_saliency(baseline, small_x, target, max_features=scaled_int(280, attack_scale, 32))
    l0, linf, l2 = perturbation_stats(small_x, adv)
    rows.append(metric_row("JSMA saliency", "evasion", "M", "R3", "0", len(train_ds), baseline_acc, f"conditional_targeted_ASR_to_{args.target_class}", conditional_targeted_success(baseline, small_x, adv, small_y, target), "Vectorized sparse-feature saliency using input Jacobian.", l0, linf, l2))

    adv = one_pixel_de_target(
        baseline,
        small_x,
        target,
        pixels=1,
        population=scaled_int(28, attack_scale, 8),
        generations=scaled_int(16, attack_scale, 4),
        mutation=0.55,
        crossover=0.75,
        seed=args.seed + 9,
    )
    l0, linf, l2 = perturbation_stats(small_x, adv)
    rows.append(metric_row("One-Pixel DE", "evasion", "M", "R4", "0", len(train_ds), baseline_acc, f"conditional_targeted_ASR_to_{args.target_class}", conditional_targeted_success(baseline, small_x, adv, small_y, target), "Poster method: differential evolution over one pixel coordinate and RGB value.", l0, linf, l2))

    adv = sparse_boundary(baseline, small_x, max_features=scaled_int(280, attack_scale, 32))
    l0, linf, l2 = perturbation_stats(small_x, adv)
    rows.append(metric_row("SparseFool-style boundary", "evasion", "M", "R4", "0", len(train_ds), baseline_acc, "conditional_untargeted_misclassification", conditional_untargeted_success(baseline, small_x, adv, small_y), "Vectorized sparse local-boundary crossing approximation.", l0, linf, l2))

    source_train_idx = [i for i, label in enumerate(base_labels) if label == source][: min(96, len(train_ds))]
    uap_train_x, uap_train_y = materialize_indices(train_ds, source_train_idx)
    delta = universal_adversarial_perturbation(
        baseline,
        uap_train_x,
        uap_train_y,
        eps=0.08,
        step=0.015,
        iters=scaled_int(5, attack_scale, 1),
        batch_size=24,
        seed=args.seed + 10,
    )
    adv = torch.clamp(attack_x + delta, 0.0, 1.0)
    l0, linf, l2 = perturbation_stats(attack_x, adv)
    rows.append(metric_row("Universal adversarial perturbation", "evasion", "U", "R2", "0", len(train_ds), baseline_acc, "conditional_untargeted_misclassification", conditional_untargeted_success(baseline, attack_x, adv, attack_y), "Poster method: one learned L-infinity perturbation shared by all source-class images.", l0, linf, l2))

    patch = adversarial_patch_eot(
        baseline,
        train_ds,
        source,
        target,
        args.adversarial_patch_size,
        iters=scaled_int(100, attack_scale, 10),
        batch_size=min(24, len(train_ds)),
        seed=args.seed + 12,
    )
    patched = apply_patch(attack_x, patch, attack_x.shape[2] - args.adversarial_patch_size, attack_x.shape[3] - args.adversarial_patch_size)
    l0, linf, l2 = perturbation_stats(attack_x, patched)
    rows.append(metric_row("Adversarial patch", "evasion", "U", "R2", "0", len(train_ds), baseline_acc, f"conditional_targeted_ASR_to_{args.target_class}", conditional_targeted_success(baseline, attack_x, patched, attack_y, target), "EOT-trained patch with random training locations; evaluated lower-right.", l0, linf, l2))

    zoo_x = attack_x[: min(args.zoo_samples, len(attack_x))]
    zoo_y = attack_y[: len(zoo_x)]
    adv, queries = zoo_target(
        baseline,
        zoo_x,
        target,
        eps=0.16,
        step=0.04,
        iters=scaled_int(10, attack_scale, 3),
        coords_per_iter=scaled_int(64, attack_scale, 8),
        seed=args.seed + 11,
    )
    l0, linf, l2 = perturbation_stats(zoo_x, adv)
    rows.append(metric_row("ZOO finite difference", "evasion", "O", "R3", "0", len(train_ds), baseline_acc, f"conditional_targeted_ASR_to_{args.target_class}", conditional_targeted_success(baseline, zoo_x, adv, zoo_y, target), f"Batched black-box finite differences; {queries} model queries.", l0, linf, l2))

    adv = boundary_search(baseline, small_x, target_guides, target, steps=scaled_int(12, attack_scale, 3))
    l0, linf, l2 = perturbation_stats(small_x, adv)
    rows.append(metric_row("Boundary / HopSkipJump search", "evasion", "O", "R3", "0", len(train_ds), baseline_acc, f"conditional_targeted_ASR_to_{args.target_class}", conditional_targeted_success(baseline, small_x, adv, small_y, target), "Poster Boundary method represented by decision-only binary search to target-class guide images.", l0, linf, l2))

    write_results(rows, args.dataset_name)
    write_sweep_results(sweep_rows, args.dataset_name)
    save_bar_chart(rows, args.dataset_name)
    sample_count = min(6, len(attack_x))
    save_examples(
        attack_x[:sample_count],
        [
            ("FGSM", fgsm(baseline, attack_x[:sample_count], attack_y[:sample_count], eps=args.fgsm_eps)),
            ("PGD", pgd(baseline, attack_x[:sample_count], attack_y[:sample_count], eps=args.pgd_eps, step=args.pgd_step, iters=args.pgd_iters)),
            ("Patch", apply_patch(attack_x[:sample_count], patch, attack_x.shape[2] - args.adversarial_patch_size, attack_x.shape[3] - args.adversarial_patch_size)),
        ],
        FIGURES_DIR / f"{dataset_slug(args.dataset_name)}_attack_examples.png",
        args.dataset_name,
    )

    for row in rows:
        print(f"{row['method']}: clean={row['clean_accuracy']} {row['attack_metric']}={row['attack_success']}")
    slug = dataset_slug(args.dataset_name)
    print(f"\nWrote {RESULTS_DIR / f'{slug}_attack_comparison.md'}")
    if sweep_rows:
        print(f"Wrote {RESULTS_DIR / f'{slug}_attack_sweep.md'}")
    print(f"Wrote {FIGURES_DIR / f'{slug}_attack_comparison_bars.png'}")


if __name__ == "__main__":
    main()
