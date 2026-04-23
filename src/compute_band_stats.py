from pathlib import Path

import torch
from torch.utils.data import DataLoader

from multispectral_dataset import EuroSATMultiSpectralDataset


DATASET_DIR = Path(
    r"C:\Users\kilic\eurosat_cnn\data\EuroSATallBands\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"
)

BATCH_SIZE = 64


def main():
    dataset = EuroSATMultiSpectralDataset(DATASET_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    channel_sum = torch.zeros(13)
    channel_sq_sum = torch.zeros(13)
    total_pixels = 0

    for images, _ in loader:
        # images shape: [B, 13, 64, 64]
        images = images / 10000.0

        b, c, h, w = images.shape
        pixels_per_batch = b * h * w

        channel_sum += images.sum(dim=[0, 2, 3])
        channel_sq_sum += (images ** 2).sum(dim=[0, 2, 3])
        total_pixels += pixels_per_batch

    mean = channel_sum / total_pixels
    std = torch.sqrt(channel_sq_sum / total_pixels - mean ** 2)

    print("Band mean:")
    print(mean.tolist())

    print("\nBand std:")
    print(std.tolist())


if __name__ == "__main__":
    main()