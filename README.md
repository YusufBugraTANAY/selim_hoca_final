# MoCo v2 ile STL-10 Üzerinde Etiketsiz Görsel Temsil Öğrenme

**YZ5511 Derin Öğrenme ve Uygulamaları · Final Projesi**
Yusuf Buğra Tanay

STL-10'un etiketsiz görüntüleri üzerinde, dinamik sözlük (kuyruk) ve momentum encoder kullanan
**Momentum Contrast (MoCo v2)** ile ResNet-18 sıfırdan eğitildi. Öğrenilen temsil etiketli verilerle
ölçüldü; embedding uzayı interaktif bir harita ve canlı görsel arama demosuyla görselleştirildi.

**Araştırma sorusu:** Etiketsiz öğrenen bir model, aynı ağın yalnız etiketli veriyle eğitilmiş halini geçebilir mi?

## Sonuçlar

STL-10 test kümesi (8.000 görüntü), ResNet-18. Ayrıntı: `notebooks/03_eval.ipynb`

| Model | kNN (%) | Test doğruluğu (%) |
|---|---|---|
| Rastgele ağ + doğrusal katman | 32,79 | 41,43 |
| Denetimli, sıfırdan (5.000 etiket) | – | 78,40 |
| **MoCo v2, donuk encoder + doğrusal katman** | 77,74 | **83,50** |
| **MoCo v2 + ince ayar (5.000 etiket)** | – | **88,32** |

### Ablasyonlar

50 epoch, `stem='imagenet'`; bu yüzden ana sonuçla değil, kendi aralarında kıyaslanmalı.
Ayrıntı: `notebooks/04_ablation.ipynb`

| Koşu | K | m | τ | Başlık | Doğrusal (%) | kNN (%) |
|---|---|---|---|---|---|---|
| **Referans** | 4096 | 0,99 | 0,1 | MLP | 70,99 | 66,46 |
| Küçük kuyruk | 256 | 0,99 | 0,1 | MLP | 71,86 | 67,40 |
| Büyük kuyruk | 16384 | 0,99 | 0,1 | MLP | 69,10 | 62,68 |
| Momentumsuz | 4096 | 0 | 0,1 | MLP | 37,06 | 26,19 |
| Düşük momentum | 4096 | 0,9 | 0,1 | MLP | 60,56 | 47,30 |
| Yüksek momentum | 4096 | 0,999 | 0,1 | MLP | 70,04 | 63,79 |
| Düşük τ | 4096 | 0,99 | 0,05 | MLP | 69,93 | 65,43 |
| Orta τ | 4096 | 0,99 | 0,2 | MLP | 69,31 | 63,29 |
| Yüksek τ | 4096 | 0,99 | 0,5 | MLP | 73,06 | 66,01 |
| v1 başlığı | 4096 | 0,99 | 0,1 | doğrusal | 73,23 | 69,34 |

- **Momentum gerekli:** m = 0'da kayıp uzun süre ln(4097) ≈ 8,318 değerinde kaldı, temsil çöktü.
- **Büyük kuyruk bu ayarda yardım etmedi:** olası neden, K büyürken m'nin sabit tutulması (sınanmadı).

### Sınırlılıklar

- Her deney tek tohumla yapıldı; 1–2 puanlık farklar kesin yorumlanmamalı.
- Ablasyonlar kısa (50 epoch). K = 16384 ile m = 0,999 birlikte denenmedi.
- Denetimli modelde hiperparametre araması yapılmadı.

## Veri

| Bölüm | Görüntü | Kullanım |
|---|---|---|
| unlabeled | 100.000 | ön-eğitim (etiket yok) |
| train | 5.000 | ön-eğitim (etiketsiz) + doğrusal katman, ince ayar ve denetimli model |
| test | 8.000 | yalnızca ölçüm |

Veri seti repoda yoktur; notebook'lar ilk çalıştırmada torchvision ile indirir (~2,6 GB).

## Eğitim ayarları (ana koşu)

| | |
|---|---|
| Omurga | ResNet-18 (3×3 ilk katman, 96×96 giriş) + MLP başlığı 512→512→128 |
| Kuyruk K / momentum m / sıcaklık τ | 4096 / 0,99 / 0,1 |
| Shuffle BN | SplitBatchNorm, 8 parça (tek GPU) |
| Optimizasyon | SGD, lr 0,06 (kosinüs), momentum 0,9, weight decay 5e-4, AMP |
| Batch / epoch | 256 / 200 (82.000 adım), yaklaşık 9,6 saat (Tesla T4) |

## Klasör yapısı

```
moco/                  çekirdek kod (notebook'lar bunu import eder)
  data.py              STL-10'u uint8 tensör olarak yükleme
  augment.py           MoCo v2 artırımları (GPU'da, batch halinde)
  model.py             SplitBatchNorm, ResNet-18, MoCo (kuyruk + momentum encoder, InfoNCE)
  train.py             kaldığı yerden devam edebilen eğitim döngüsü
  evaluate.py          özellik çıkarma + ağırlıklı kNN
  linear.py            doğrusal ölçüm (linear probe)
  supervised.py        denetimli eğitim ve ince ayar
  demo_assets.py       demo için özellik + UMAP dışa aktarma
  storage.py           checkpoint kaydetme (Colab diski / Drive / Hugging Face)
notebooks/             çalıştırılma sırasıyla, çıktılarıyla birlikte
  00_setup             ortam, veri ve hız testi
  01_data_aug          artırım figürü
  02_train_moco        ana ön-eğitim (200 epoch)
  03_eval              kNN, doğrusal ölçüm, denetimli model, ince ayar
  04_ablation          K, m, τ ve projeksiyon başlığı deneyleri
  05_export_emb        demo için embedding'ler ve UMAP haritaları
  06_demo              demoyu başlatır
demo/app.py            Gradio arayüzü: embedding haritası + görsel arama
```

## Çalıştırma

1. Notebook'u Google Colab'da (tarayıcı ya da VS Code'daki Colab eklentisi) GPU ile aç.
2. Hücreleri sırayla çalıştır. İlk hücre bu repoyu Colab'a kendisi indirir.
3. Checkpoint'ler kişisel ve özel bir Hugging Face deposuna yedeklenir; bunun için kendi **Write** yetkili
   token'ın sorulur. Yedek istemiyorsan ikinci hücrede `HF_REPO = None` yap.

Eğitilmiş ağırlıklar repoda değildir. 03, 05 ve 06'yı çalıştırmak için önce 02 ile modelin eğitilmesi
(ya da ağırlıkların proje sahibinden istenmesi) gerekir. Sonuçlar notebook çıktılarında görülebilir.

## Kaynaklar

- He, Fan, Wu, Xie, Girshick. *Momentum Contrast for Unsupervised Visual Representation Learning.* CVPR 2020. arXiv:1911.05722
- Chen, Fan, Girshick, He. *Improved Baselines with Momentum Contrastive Learning.* 2020. arXiv:2003.04297
- Coates, Ng, Lee. *An Analysis of Single-Layer Networks in Unsupervised Feature Learning.* AISTATS 2011 (STL-10).
