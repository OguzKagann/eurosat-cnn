# 🌍 EuroSAT Land Use Classification (RGB vs Multispectral CNN)

Bu projede Sentinel-2 uydu görüntüleri kullanılarak arazi kullanım sınıflandırması yapılmıştır.  
Hem klasik **RGB veri** hem de **13-band multispectral veri** ile CNN modelleri eğitilmiş ve karşılaştırılmıştır.

---

## 📌 Proje Amacı

Uydu görüntülerinden aşağıdaki arazi sınıflarını otomatik olarak tespit etmek:

- AnnualCrop
- Forest
- HerbaceousVegetation
- Highway
- Industrial
- Pasture
- PermanentCrop
- Residential
- River
- SeaLake

---

## 🛰️ Dataset

Kullanılan veri seti: **EuroSAT**

- 27.000 görüntü
- 10 sınıf
- Sentinel-2 uydu verisi

İki farklı versiyon kullanıldı:

| Tür | Açıklama |
|-----|--------|
| RGB | 3 kanal (görünür spektrum) |
| Multispectral | 13 kanal (NIR + diğer bantlar dahil) |

---

## 🧠 Kullanılan Model

Her iki deneyde de aynı CNN mimarisi kullanıldı:

- 3 adet Convolution katmanı
- ReLU aktivasyon
- MaxPooling
- Fully Connected katmanlar

Tek fark:

| Model | Giriş Kanalı |
|------|-------------|
| RGB Model | 3 |
| Multispectral Model | 13 |

---

## 📊 Sonuçlar

### 🔥 Karşılaştırma

| Model | Veri | Kanal | Test Accuracy | Weighted F1 |
|------|------|------|--------------|------------|
| CNN (Baseline) | RGB | 3 | **0.9009** | 0.9003 |
| CNN (Multispectral) | Sentinel-2 | 13 | **0.9600** | 0.9600 |

👉 Multispectral veri ile **~%6 performans artışı** elde edilmiştir.

---

## 📈 Eğitim Grafikleri

### RGB Model
![RGB Accuracy](outputs/plots/accuracy_curve.png)

### Multispectral Model
![MS Accuracy](outputs/plots/accuracy_curve_ms.png)

---

## 📊 Confusion Matrix

### Multispectral Model
![Confusion Matrix](outputs/plots/confusion_matrix_ms.png)

---

## 🔍 Grad-CAM (Model Açıklanabilirliği)

Modelin karar verirken hangi bölgelere odaklandığını görmek için Grad-CAM kullanılmıştır.

![GradCAM](outputs/plots/gradcam_result.png)

---

## 🧪 Multispectral Veri Görselleştirme

13-band veri doğrudan görüntülenemediği için band kombinasyonları ile görselleştirme yapılmıştır.

![Multispectral](outputs/plots/multispectral_visualization.png)

---

## 🧠 Yorum

Multispectral veri:

- RGB’den daha fazla spektral bilgi içerir
- Özellikle:
  - bitki örtüsü
  - su alanları
  - tarım bölgeleri

için daha ayırt edici özellikler sağlar

Bu nedenle model performansı önemli ölçüde artmıştır.

---

## 🛠️ Kullanım

### Kurulum

```bash
pip install torch torchvision matplotlib seaborn scikit-learn tifffile