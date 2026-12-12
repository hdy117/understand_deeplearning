"""CIFAR-10 图像分类数据集。

目录约定（与 flow_matching 共用同一份导出）：
    <data_dir>/train/<class_name>/*.png
    <data_dir>/test/<class_name>/*.png

数据集职责只有两件：解码 PNG、做增强。patch 切分与投影全部由模型的卷积
stem 完成（见 ``model/model.py`` 的 ``ConvPatchStem``），因此这里直接返回
``[3, H, W]`` 原图。
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image

from utils import get_logger

logger = get_logger()

CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


class ImageDataset(Dataset):
    """按目录读取图像，返回 ``([3, H, W] float32, label)``。

    训练集启用 RandomCrop(padding=4) + RandomHorizontalFlip。
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        augment: bool = False,
    ) -> None:
        self.root = Path(root) / split
        self.augment = augment

        classes = sorted(
            name for name in os.listdir(self.root) if (self.root / name).is_dir()
        )
        if not classes:
            raise ValueError(f"no class directories found under {self.root}")

        self.classes = tuple(classes)
        self.class_to_idx = {name: i for i, name in enumerate(classes)}

        self.paths: list[Path] = []
        self.labels: list[int] = []
        for class_name in classes:
            class_dir = self.root / class_name
            for file_name in sorted(os.listdir(class_dir)):
                if not file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                self.paths.append(class_dir / file_name)
                self.labels.append(self.class_to_idx[class_name])

        if not self.paths:
            raise ValueError(f"no images found under {self.root}")

        logger.info(
            "{}: {} images, {} classes{}",
            split,
            len(self.paths),
            len(self.classes),
            " (augmented)" if augment else "",
        )

    def __len__(self) -> int:
        return len(self.paths)

    def _augment(self, image: torch.Tensor) -> torch.Tensor:
        """在 [3, H, W] 上做 RandomCrop(32, padding=4) + HorizontalFlip。"""
        _, h, w = image.shape
        pad = 4
        # 反射填充比零填充更自然，避免把黑边当成真实像素
        image = torch.nn.functional.pad(image, (pad,) * 4, mode="reflect")
        top = torch.randint(0, 2 * pad + 1, (1,)).item()
        left = torch.randint(0, 2 * pad + 1, (1,)).item()
        image = image[:, top : top + h, left : left + w]
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[2])
        return image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = read_image(str(self.paths[index])).float() / 255.0  # [3, H, W]
        if self.augment:
            image = self._augment(image)
        return image, self.labels[index]


def build_dataloaders(
    data_dir: str | Path,
    *,
    batch_size: int = 512,
    num_workers: int = 16,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 8,
    device: str | torch.device = "cuda",
) -> tuple[DataLoader, DataLoader, tuple[str, ...]]:
    """构建 train/test DataLoader，返回 (train, test, classes)。

    ``num_workers`` / ``prefetch_factor`` 是给 GPU 喂数据的关键：太小 GPU 会
    等 CPU 解码 PNG；太大抢内存。persistent_workers 避免每个 epoch 重启进程。
    """
    train_set = ImageDataset(data_dir, "train", augment=True)
    test_set = ImageDataset(data_dir, "test", augment=False)

    if train_set.classes != test_set.classes:
        raise ValueError("train and test class sets differ")

    is_cuda = torch.device(device).type == "cuda"
    # 只有 CUDA 时 pin_memory 才有意义
    pin_memory = pin_memory and is_cuda
    workers = num_workers if is_cuda else 0
    # prefetch_factor 只在 num_workers > 0 时合法
    prefetch = prefetch_factor if workers > 0 else None
    persistent = persistent_workers and workers > 0

    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
    )

    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **common)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **common)

    return train_loader, test_loader, train_set.classes


if __name__ == "__main__":
    import time

    data_dir = Path(__file__).resolve().parent / "data"
    train_loader, test_loader, classes = build_dataloaders(
        data_dir, batch_size=128, num_workers=4, device="cpu"
    )
    logger.info("classes: {}", classes)

    images, labels = next(iter(train_loader))
    logger.info("batch images shape: {}", tuple(images.shape))
    logger.info("batch labels shape: {}", tuple(labels.shape))

    start = time.perf_counter()
    for i, _ in enumerate(train_loader):
        if i == 20:
            break
    elapsed = time.perf_counter() - start
    logger.info("{} batches in {:.2f}s", i + 1, elapsed)
