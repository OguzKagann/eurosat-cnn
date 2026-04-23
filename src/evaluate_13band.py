from pathlib import Path
import random

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, random_split

from multispectral_dataset import EuroSATMultiSpectralDataset


DATASET_DIR = Path(
    r"C:\Users\kilic\eurosat_cnn\data\EuroSATallBands\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"
)
OUTPUT_DIR = Path(r"C:\Users\kilic\eurosat_cnn\outputs")
MODEL_PATH = OUTPUT_DIR / "models" / "best_eurosat_ms_cnn.pth"
PLOT_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = OUTPUT_DIR / "reports"

PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BAND_MEAN = [
    0.13537268340587616, 0.11172021180391312, 0.10418852418661118,
    0.09465544670820236, 0.1199188083410263, 0.20030073821544647,
    0.2374008595943451, 0.23012198507785797, 0.07321822643280029,
    0.0012099517043679953, 0.18206974864006042, 0.11182032525539398,
    0.25997841358184814
]

BAND_STD = [
    0.024529222398996353, 0.03334397077560425, 0.03952185437083244,
    0.05944787338376045, 0.056701477617025375, 0.08610191941261292,
    0.10869716852903366, 0.11183196306228638, 0.040384355932474136,
    0.0004729400097858161, 0.10025912523269653, 0.0760623961687088,
    0.12316770106554031
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MultiSpectralNormalize:
    def __init__(self, mean, std, scale=10000.0):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)
        self.scale = scale

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x / self.scale
        return (x - self.mean) / self.std


class EuroSATCNN13(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(13, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


@torch.no_grad()
def main():
    set_seed(SEED)

    print(f"Kullanılan cihaz: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    transform = MultiSpectralNormalize(BAND_MEAN, BAND_STD)

    full_dataset = EuroSATMultiSpectralDataset(DATASET_DIR, transform=transform)
    class_names = full_dataset.classes
    num_classes = len(class_names)

    total_size = len(full_dataset)
    train_size = int(total_size * 0.7)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size

    _, _, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    model = EuroSATCNN13(num_classes=num_classes).to(DEVICE)

    if not MODEL_PATH.exists():
        print(f"Model bulunamadı: {MODEL_PATH}")
        return

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    all_preds = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    report_text = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4
    )

    print("\nClassification Report:\n")
    print(report_text)

    report_path = REPORT_DIR / "classification_report_ms.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"Classification report kaydedildi: {report_path}")

    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.title("EuroSAT 13-Band Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    cm_path = PLOT_DIR / "confusion_matrix_ms.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()

    print(f"Confusion matrix kaydedildi: {cm_path}")


if __name__ == "__main__":
    main()