# MoCo v2 ile STL-10 Üzerinde Etiketsiz Görsel Temsil Öğrenme

**YZ5511 Derin Öğrenme ve Uygulamaları — Final Projesi**
Yusuf Buğra Tanay

STL-10'un 100.000 etiketsiz görüntüsü üzerinde, dinamik sözlük (kuyruk) ve momentum encoder kullanan
**Momentum Contrast (MoCo v2)** ile ResNet-18 ön-eğitimi; öğrenilen embedding uzayının interaktif
görselleştirilmesi ve canlı görsel arama demosu.

## Klasör yapısı

```
moco/                  çekirdek kod (notebook'lar bunu import eder)
  data.py              STL-10'u uint8 tensör olarak yükleme
  augment.py           MoCo v2 augmentasyonları — GPU'da, batch halinde
  model.py             SplitBatchNorm (Shuffle BN), ResNet-18, MoCo (kuyruk + momentum encoder)
  evaluate.py          özellik çıkarma + ağırlıklı kNN
  linear.py            linear probe
  supervised.py        supervised baseline / fine-tune
  demo_assets.py       demo için özellik + UMAP dışa aktarma
  storage.py           checkpoint kaydetme (Colab diski / Drive / Hugging Face Hub)
  train.py             kaldığı yerden devam edebilen eğitim döngüsü + hız testi
notebooks/
  00_setup.ipynb       GPU, veri, kaydetme ve hız testi
  01_data_aug.ipynb    augmentasyon figürü
  02_train_moco.ipynb  ana ön-eğitim
  03_eval.ipynb        linear probe, kNN, supervised karşılaştırma
  04_ablation.ipynb    kuyruk boyu K ve momentum m deneyleri
  05_export_emb.ipynb  demo için embedding'ler + hizalanmış UMAP haritaları
  06_demo.ipynb        demoyu Colab'da başlatır (herkese açık gradio.live linki)
demo/app.py            Gradio arayüzü — embedding haritası + görsel arama (CPU yeterli)
```

## Kurulum (bir kerelik)

1. **GitHub reposu:** Bu klasörü VS Code'da aç → sol menüde *Source Control* → **Publish to GitHub** →
   *public* seç. (Private seçersen Colab'da `git clone` için token gerekir.)
   (Repo adresi notebook'larda hazır.)
2. **Hugging Face (checkpoint yedeği):** huggingface.co'da hesap aç → *Settings → Access Tokens* →
   **Write** yetkili bir token oluştur. Kullanıcı adın token'dan otomatik bulunur.
   Repo kod tarafından otomatik ve **private** olarak oluşturulur. Token'ı notebook sorduğunda yapıştır.
   Token'ı koda ya da GitHub'a yazma.
3. **VS Code eklentileri:** *Jupyter* ve Google'ın *Colab* eklentisi.
4. Notebook aç → sağ üst **Select Kernel → Colab → New Colab Server → GPU (T4)**.

## Çalışma döngüsü

* Kodu (`moco/` altında) VS Code'da düzenle → **commit + push**.
* Notebook'un ilk hücresi her çalıştığında `git pull` yapar. Bir `.py` dosyasını değiştirdiysen
  kerneli yeniden başlat (*Restart*), sonra hücreleri tekrar çalıştır.
* Kernel Google'ın makinesinde çalışır: senin bilgisayarındaki dosyaları **göremez**. Kod GitHub'dan,
  veri Stanford'dan gelir, sonuçlar Hugging Face'e gider.

## Varsayılan hiperparametreler

| | |
|---|---|
| Backbone | ResNet-18 (3×3 stem, 96 px) + MLP head 512→512→128 |
| Kuyruk K / momentum m / sıcaklık τ | 4096 / 0.99 / 0.1 |
| Shuffle BN | SplitBatchNorm, 8 parça |
| Optimizasyon | SGD, lr 0.06, momentum 0.9, wd 5e-4, cosine, batch 256, AMP |
| Ön-eğitim verisi | unlabeled + train = 105.000 görüntü (etiketsiz) |
| İzleme | ağırlıklı kNN (k=200, t=0.1), 5k train → 8k test |

## Yol haritası

- [x] Çekirdek kod (kuyruk, momentum encoder, Shuffle BN, GPU augmentasyonu, devam ettirilebilir eğitim)
- [x] 00 — hız testi → epoch sayısına karar
- [x] 02 — ana eğitim (200 epoch, kNN ≈ %78)
- [ ] 03 — linear probe, random init ve supervised karşılaştırma
- [ ] 04 — ablasyonlar (K, m)
- [ ] 05 + demo — UMAP embedding haritası (epoch kaydırıcılı), canlı görsel arama
- [ ] Rapor + sunum

## Kaynaklar

- He, Fan, Wu, Xie, Girshick. *Momentum Contrast for Unsupervised Visual Representation Learning.* CVPR 2020.
- Chen, Fan, Girshick, He. *Improved Baselines with Momentum Contrastive Learning.* arXiv:2003.04297, 2020.
- Coates, Lee, Ng. *An Analysis of Single-Layer Networks in Unsupervised Feature Learning.* AISTATS 2011 (STL-10).
