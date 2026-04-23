from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from multispectral_dataset import EuroSATMultiSpectralDataset


DATASET_DIR = Path(
    r"C:\Users\kilic\eurosat_cnn\data\EuroSATallBands\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"
)
OUTPUT_DIR = Path(r"C:\Users\kilic\eurosat_cnn\outputs")
MODEL_DIR = OUTPUT_DIR / "models"
PLOT_DIR = OUTPUT_DIR / "plots"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 128
NUM_EPOCHS = 15
LEARNING_RATE = 0.001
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


def calculate_accuracy(outputs, labels):
    preds = outputs.argmax(dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_acc = 0.0

    progress_bar = tqdm(loader, desc="Train", leave=False)

    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)
        acc = calculate_accuracy(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_acc += acc

        progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

    return running_loss / len(loader), running_acc / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="Eval"):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0

    progress_bar = tqdm(loader, desc=desc, leave=False)

    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)
        acc = calculate_accuracy(outputs, labels)

        running_loss += loss.item()
        running_acc += acc

        progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

    return running_loss / len(loader), running_acc / len(loader)


def plot_history(train_losses, val_losses, train_accs, val_accs):
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("13-Band Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "loss_curve_ms.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accs, label="Train Accuracy")
    plt.plot(epochs, val_accs, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("13-Band Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "accuracy_curve_ms.png")
    plt.close()


def main():
    set_seed(SEED)

    print(f"Kullanılan cihaz: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    transform = MultiSpectralNormalize(BAND_MEAN, BAND_STD)

    full_dataset = EuroSATMultiSpectralDataset(DATASET_DIR, transform=transform)
    class_names = full_dataset.classes
    num_classes = len(class_names)

    print("\nSınıflar:")
    for i, class_name in enumerate(class_names):
        print(f"{i}: {class_name}")

    total_size = len(full_dataset)
    train_size = int(total_size * 0.7)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    print(f"\nToplam veri: {total_size}")
    print(f"Train: {len(train_dataset)}")
    print(f"Validation: {len(val_dataset)}")
    print(f"Test: {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    model = EuroSATCNN13(num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE, desc="Validation")

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_DIR / "best_eurosat_ms_cnn.pth")
            print("En iyi MS model kaydedildi.")

    total_time = time.time() - start_time
    print(f"\nToplam eğitim süresi: {total_time / 60:.2f} dakika")

    print("\nTest seti üzerinde değerlendirme yapılıyor...")
    model.load_state_dict(torch.load(MODEL_DIR / "best_eurosat_ms_cnn.pth", map_location=DEVICE))
    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE, desc="Test")

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    plot_history(train_losses, val_losses, train_accs, val_accs)
    print("\nGrafikler kaydedildi:")
    print(PLOT_DIR / "loss_curve_ms.png")
    print(PLOT_DIR / "accuracy_curve_ms.png")


if __name__ == "__main__":
    main()