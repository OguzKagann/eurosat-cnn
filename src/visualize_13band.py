from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import tifffile


DATASET_DIR = Path(
    r"C:\Users\kilic\eurosat_cnn\data\EuroSATallBands\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"
)
OUTPUT_DIR = Path(r"C:\Users\kilic\eurosat_cnn\outputs\plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def normalize_band(band: np.ndarray) -> np.ndarray:
    band = band.astype(np.float32)
    band_min = band.min()
    band_max = band.max()

    if band_max - band_min == 0:
        return np.zeros_like(band, dtype=np.float32)

    band = (band - band_min) / (band_max - band_min)
    return band


def build_rgb_composite(arr: np.ndarray) -> np.ndarray:
    """
    EuroSAT allBands dizisi: (64, 64, 13)
    Basit görünür RGB benzeri gösterim için ilk 3 bandı alıyoruz.
    Bu tamamen görselleştirme amaçlıdır.
    """
    r = normalize_band(arr[:, :, 0])
    g = normalize_band(arr[:, :, 1])
    b = normalize_band(arr[:, :, 2])

    rgb = np.stack([r, g, b], axis=-1)
    return rgb


def build_false_color_composite(arr: np.ndarray) -> np.ndarray:
    """
    Basit false-color gösterim:
    NIR benzeri bir bandı kırmızı kanala,
    görünür bandlardan ikisini yeşil/maviye koyuyoruz.
    Kanal eşleşmesi akademik analiz değil, görsel kontrol amaçlı.
    """
    nir = normalize_band(arr[:, :, 3])
    red = normalize_band(arr[:, :, 2])
    green = normalize_band(arr[:, :, 1])

    composite = np.stack([nir, red, green], axis=-1)
    return composite


def pick_sample(class_name: str | None = None):
    class_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])

    if class_name is not None:
        class_dirs = [p for p in class_dirs if p.name == class_name]
        if not class_dirs:
            raise ValueError(f"Sınıf bulunamadı: {class_name}")

    chosen_class_dir = random.choice(class_dirs)
    tif_files = sorted(chosen_class_dir.glob("*.tif"))
    if not tif_files:
        raise ValueError(f"TIF dosyası bulunamadı: {chosen_class_dir}")

    chosen_file = random.choice(tif_files)
    return chosen_file, chosen_class_dir.name


def main():
    set_seed(SEED)

    # İstersen belirli sınıf ver:
    # sample_path, true_class = pick_sample("Forest")
    sample_path, true_class = pick_sample()

    arr = tifffile.imread(sample_path)

    print(f"Seçilen dosya: {sample_path}")
    print(f"Sınıf: {true_class}")
    print(f"Shape: {arr.shape}")
    print(f"Dtype: {arr.dtype}")
    print(f"Min: {arr.min()} | Max: {arr.max()}")

    rgb = build_rgb_composite(arr)
    false_color = build_false_color_composite(arr)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(rgb)
    plt.title(f"RGB Benzeri Görünüm\n{true_class}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(false_color)
    plt.title(f"False Color Görünüm\n{true_class}")
    plt.axis("off")

    plt.tight_layout()

    save_path = OUTPUT_DIR / "multispectral_visualization.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Görselleştirme kaydedildi: {save_path}")


if __name__ == "__main__":
    main()