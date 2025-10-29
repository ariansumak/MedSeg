import glob
import os
import warnings
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

__all__: Sequence[str] = ("PhC",)

_MODULE_DIR = Path(__file__).resolve().parent
_DEFAULT_ROOT_CANDIDATES = (
    _MODULE_DIR / "phc_data",
    _MODULE_DIR.parent / "phc_data",
    _MODULE_DIR.parent.parent / "phc_data",
)


class PhC(Dataset):
    """Phase Contrast microscopy cell dataset loader.

    The dataset is expected to follow the structure::

        <root>/
            train/
                images/*.jpg
                labels/*.png
            test/
                images/*.jpg
                labels/*.png

    Parameters
    ----------
    split:
        Which subset to load. Either ``"train"``, ``"test"``, or ``"val"`` (if available).
    train:
        Deprecated bool flag maintained for backwards compatibility.
    transform:
        Transform applied to the image tensors. If ``None`` the raw PIL image is returned.
    target_transform:
        Transform applied to the label tensors. Defaults to ``transform`` when not provided.
    root:
        Root directory containing the dataset. Resolved in order: explicit ``root``, the
        ``PHC_DATASET_PATH`` environment variable, ``lib/dataset/phc_data``, ``lib/phc_data``,
        then ``<project>/phc_data``.
    """

    def __init__(
        self,
        train: Optional[bool] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        root: Optional[str] = None,
        split: str = "train",
    ) -> None:
        self.transform = transform
        self.target_transform = target_transform if target_transform is not None else transform

        def _to_path(value: Optional[str]) -> Optional[Path]:
            if value is None:
                return None
            value = value.strip()
            return Path(value) if value else None

        env_root = _to_path(os.environ.get("PHC_DATASET_PATH"))
        explicit_root = _to_path(root)

        if explicit_root is not None:
            candidates = [explicit_root]
        else:
            candidates = []
        if env_root is not None and env_root not in candidates:
            candidates.append(env_root)
        for default_root in _DEFAULT_ROOT_CANDIDATES:
            if default_root not in candidates:
                candidates.append(default_root)

        resolved_root: Optional[Path] = None
        for candidate in candidates:
            if (candidate / "train" / "images").is_dir():
                resolved_root = candidate
                break
        if resolved_root is None:
            search_paths = ", ".join(str(path) for path in candidates)
            raise FileNotFoundError(
                "Could not locate the PhC dataset. Expected to find a 'train/images' directory in one of: "
                f"{search_paths}. Set PHC_DATASET_PATH, pass `root=`, or place the dataset accordingly."
            )

        self.root = str(resolved_root)

        if train is not None:
            warnings.warn(
                "`train` argument is deprecated; use `split='train'|'test'` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            split = "train" if train else "test"

        if split not in {"train", "test", "val", "validation"}:
            raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'test', or 'val'.")
        if split in {"val", "validation"}:
            split = "val"

        self.split = split
        data_path = os.path.join(self.root, split)
        images_dir = os.path.join(data_path, "images")
        labels_dir = os.path.join(data_path, "labels")

        if not os.path.isdir(images_dir) or not os.path.isdir(labels_dir):
            raise FileNotFoundError(
                f"Could not find dataset directories at {images_dir} and {labels_dir}. "
                "Set PHC_DATASET_PATH or pass `root=` when instantiating PhC."
            )

        self.image_paths = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
        self.label_paths = sorted(glob.glob(os.path.join(labels_dir, "*.png")))

        if len(self.image_paths) != len(self.label_paths):
            raise RuntimeError(
                "Mismatched number of images and labels: "
                f"{len(self.image_paths)} images vs {len(self.label_paths)} labels."
            )
        if not self.image_paths:
            raise RuntimeError(f"No samples found under {images_dir}.")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[idx]
        label_path = self.label_paths[idx]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
        with Image.open(label_path) as label:
            # Labels are stored as binary PNGs; ensure single channel
            label = label.convert("L")

        image_tensor: torch.Tensor
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        if self.target_transform is not None:
            label_tensor = self.target_transform(label)
        else:
            label_tensor = torch.from_numpy(np.array(label, dtype="float32", copy=True))[None] / 255.0

        return image_tensor, label_tensor
