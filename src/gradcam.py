from pathlib import Path
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms


DATASET_DIR = Path(r"C:\Users\kilic\eurosat_cnn\data\EuroSAT")
MODEL_PATH = Path(r"C:\Users\kilic\eurosat_cnn\outputs\models\best_eurosat_cnn.pth")
OUTPUT_DIR = Path(r"C:\Users\kilic\eurosat_cnn\outputs\plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMAGE_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EuroSATCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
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


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_class_names():
    class_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])
    return [p.name for p in class_dirs]


def pick_sample_image(class_name: str | None = None):
    class_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])

    if class_name is not None:
        class_dirs = [p for p in class_dirs if p.name == class_name]
        if not class_dirs:
            raise ValueError(f"Sınıf bulunamadı: {class_name}")

    chosen_class_dir = random.choice(class_dirs)
    image_paths = list(chosen_class_dir.glob("*.jpg"))
    if not image_paths:
        raise ValueError(f"Görüntü bulunamadı: {chosen_class_dir}")

    chosen_image = random.choice(image_paths)
    return chosen_image, chosen_class_dir.name


def preprocess_image(image_path: Path):
    raw_image = Image.open(image_path).convert("RGB")
    raw_image = raw_image.resize((IMAGE_SIZE, IMAGE_SIZE))
    raw_np = np.array(raw_image)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    input_tensor = transform(raw_image).unsqueeze(0).to(DEVICE)
    return raw_np, input_tensor


def generate_gradcam(model, input_tensor, target_layer):
    activations = None
    gradients = None

    def forward_hook(module, inp, out):
        nonlocal activations
        activations = out.detach()

    def backward_hook(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0].detach()

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    model.zero_grad()
    output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()
    score = output[0, pred_class]
    score.backward()

    forward_handle.remove()
    backward_handle.remove()

    pooled_gradients = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (pooled_gradients * activations).sum(dim=1).squeeze()
    cam = torch.relu(cam)

    cam = cam.cpu().numpy()
    cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))

    if cam.max() > 0:
        cam = cam / cam.max()

    return cam, pred_class


def overlay_heatmap_on_image(raw_image_np, cam):
    heatmap = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(raw_image_np, 0.6, heatmap, 0.4, 0)
    return heatmap, overlay


def save_visualization(raw_image, heatmap, overlay, title_text, save_path):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(raw_image)
    plt.title("Orijinal Görüntü")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap)
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title(title_text)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    set_seed(SEED)

    print(f"Kullanılan cihaz: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    class_names = get_class_names()
    num_classes = len(class_names)

    model = EuroSATCNN(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    image_path, true_class = pick_sample_image("Forest")
    print(f"Seçilen görüntü: {image_path}")
    print(f"Gerçek sınıf: {true_class}")

    raw_image_np, input_tensor = preprocess_image(image_path)

    target_layer = model.features[6]
    cam, pred_class_idx = generate_gradcam(model, input_tensor, target_layer)
    predicted_class = class_names[pred_class_idx]

    heatmap, overlay = overlay_heatmap_on_image(raw_image_np, cam)

    title_text = f"Tahmin: {predicted_class} | Gerçek: {true_class}"
    save_path = OUTPUT_DIR / "gradcam_result.png"

    save_visualization(raw_image_np, heatmap, overlay, title_text, save_path)

    print(f"Tahmin edilen sınıf: {predicted_class}")
    print(f"Grad-CAM çıktısı kaydedildi: {save_path}")


if __name__ == "__main__":
    main()