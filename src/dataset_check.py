from pathlib import Path
from PIL import Image

DATASET_DIR = Path(r"C:\Users\kilic\eurosat_cnn\data\EuroSAT")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():
    if not DATASET_DIR.exists():
        print(f"Dataset klasörü bulunamadı: {DATASET_DIR}")
        return

    class_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])

    print(f"Toplam sınıf sayısı: {len(class_dirs)}")
    print("Sınıflar:")
    for class_dir in class_dirs:
        print(f" - {class_dir.name}")

    total_images = 0
    first_image_path = None

    print("\nSınıf başına görüntü sayıları:")
    for class_dir in class_dirs:
        images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        print(f"{class_dir.name}: {len(images)}")
        total_images += len(images)

        if first_image_path is None and images:
            first_image_path = images[0]

    print(f"\nToplam görüntü sayısı: {total_images}")

    if first_image_path is not None:
        with Image.open(first_image_path) as img:
            print(f"\nÖrnek görüntü: {first_image_path.name}")
            print(f"Görüntü boyutu: {img.size}")
            print(f"Görüntü modu: {img.mode}")
    else:
        print("Hiç görüntü bulunamadı.")


if __name__ == "__main__":
    main()