from pathlib import Path
from typing import Callable

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset


class EuroSATMultiSpectralDataset(Dataset):
    def __init__(
        self,
        root_dir: str | Path,
        transform: Callable | None = None,
        return_paths: bool = False,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.return_paths = return_paths

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset klasörü bulunamadı: {self.root_dir}")

        self.class_dirs = sorted([p for p in self.root_dir.iterdir() if p.is_dir()])
        self.classes = [p.name for p in self.class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

        self.samples: list[tuple[Path, int]] = []
        for class_dir in self.class_dirs:
            label = self.class_to_idx[class_dir.name]
            tif_files = sorted(class_dir.glob("*.tif"))
            for tif_file in tif_files:
                self.samples.append((tif_file, label))

        if not self.samples:
            raise RuntimeError(f"Hiç .tif dosyası bulunamadı: {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        file_path, label = self.samples[index]

        arr = tifffile.imread(file_path)  # (H, W, C)
        if arr.ndim != 3:
            raise ValueError(f"Beklenmeyen shape: {arr.shape} | Dosya: {file_path}")

        arr = arr.astype(np.float32)

        # (H, W, C) -> (C, H, W)
        arr = np.transpose(arr, (2, 0, 1))

        image = torch.from_numpy(arr)
        target = torch.tensor(label, dtype=torch.long)

        if self.transform is not None:
            image = self.transform(image)

        if self.return_paths:
            return image, target, str(file_path)

        return image, target