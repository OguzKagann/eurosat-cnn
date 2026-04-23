from pathlib import Path
import numpy as np
import tifffile

DATASET_DIR = Path(
    r"C:\Users\kilic\eurosat_cnn\data\EuroSATallBands\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"
)

IMAGE_EXTENSIONS = {".tif", ".tiff"}


def describe_array(arr: np.ndarray) -> None:
    print(f"Shape: {arr.shape}")
    print(f"Dtype: {arr.dtype}")
    print(f"Min: {arr.min()}")
    print(f"Max: {arr.max()}")

    if arr.ndim == 3:
        # (H, W, C) veya (C, H, W) olabilir
        if arr.shape[-1] <= 20:
            print(f"Muhtemel kanal sayısı (son eksen): {arr.shape[-1]}")
        if arr.shape[0] <= 20:
            print(f"Muhtemel kanal sayısı (ilk eksen): {arr.shape[0]}")


def main():
    if not DATASET_DIR.exists():
        print(f"Klasör bulunamadı: {DATASET_DIR}")
        return

    class_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])

    print(f"Toplam sınıf sayısı: {len(class_dirs)}")
    print("Sınıflar:")
    for class_dir in class_dirs:
        print(f" - {class_dir.name}")

    total_files = 0
    first_file = None

    print("\nSınıf başına dosya sayıları:")
    for class_dir in class_dirs:
        files = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        print(f"{class_dir.name}: {len(files)}")
        total_files += len(files)

        if first_file is None and files:
            first_file = files[0]

    print(f"\nToplam dosya sayısı: {total_files}")

    if first_file is None:
        print("Hiç tif dosyası bulunamadı.")
        return

    print(f"\nÖrnek dosya: {first_file}")

    arr = tifffile.imread(first_file)
    describe_array(arr)

    # İlk birkaç dosyada tutarlılık kontrolü
    print("\nİlk 5 örnek için kısa kontrol:")
    checked = 0
    for class_dir in class_dirs:
        files = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        for file_path in files[:1]:
            arr = tifffile.imread(file_path)
            print(f"{file_path.name} -> shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}")
            checked += 1
            if checked >= 5:
                return


if __name__ == "__main__":
    main()