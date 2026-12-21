"""MoCo v2 · STL-10 — interaktif demo (Gradio).

Sekmeler
  1. Embedding haritası : 8k test görüntüsünün 2-D UMAP'i, epoch seçici (0 = rastgele -> 200 = MoCo)
                          + küçük resimli harita + o epoch'taki kNN doğruluğu
  2. Görsel arama       : görüntü yükle ya da rastgele seç -> en yakın 12 komşu,
                          seçilen encoder ile rastgele encoder yan yana

Çalıştırma
  Colab : notebooks/06_demo.ipynb  (share=True ile herkese açık bir link verir)
  Yerel : python demo/app.py --assets demo_assets.npz --run-dir runs/moco_main
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
import matplotlib
import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402

from moco import knn_predict, load_backbone, normalize  # noqa: E402

PALETTE = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
           "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"]
CLASSES_TR = {"airplane": "uçak", "bird": "kuş", "car": "araba", "cat": "kedi", "deer": "geyik",
              "dog": "köpek", "horse": "at", "monkey": "maymun", "ship": "gemi", "truck": "kamyon"}


class Demo:
    def __init__(self, assets_path, run_dir, n_thumbs=350, seed=0):
        z = np.load(assets_path)
        self.images = z["images"]                       # [N,96,96,3] uint8
        self.labels = z["labels"]
        self.n_test = int(z["n_test"])
        self.epochs = [int(e) for e in z["epochs"]]
        self.classes = [CLASSES_TR.get(c, c) for c in z["classes"].tolist()]
        self.stem = str(z["stem"])
        self.feats = {e: F.normalize(torch.from_numpy(f).float(), dim=1)
                      for e, f in zip(self.epochs, z["feats"])}
        self.coords = dict(zip(self.epochs, z["coords"]))
        self.final = self.epochs[-1]
        run_dir = Path(run_dir)
        self.backbones = {}
        for e in self.epochs:
            p = run_dir / f"backbone_ep{e:03d}.pt"
            if p.exists():
                self.backbones[e] = load_backbone(torch.load(p, map_location="cpu"),
                                                  self.stem, "cpu").eval()
        rng = np.random.default_rng(seed)
        self.thumb_idx = rng.choice(self.n_test, min(n_thumbs, self.n_test), replace=False)
        self.knn = {e: self._knn_acc(e) for e in self.epochs}

    # ------------------------------------------------------------------ helpers
    def ep_name(self, e):
        return "rastgele başlatma" if e == 0 else f"epoch {e}"

    def _knn_acc(self, e):
        f = self.feats[e]
        te, tr = f[:self.n_test], f[self.n_test:]
        y_te = torch.from_numpy(self.labels[:self.n_test])
        y_tr = torch.from_numpy(self.labels[self.n_test:])
        pred = knn_predict(te, tr, y_tr, k=min(200, len(tr)))
        return (pred == y_te).float().mean().item() * 100

    # ------------------------------------------------------------- tab 1: map
    def map_figure(self, e):
        xy, y = self.coords[e], self.labels[:self.n_test]
        fig = go.Figure()
        for c, name in enumerate(self.classes):
            m = y == c
            idx = np.nonzero(m)[0]
            fig.add_trace(go.Scattergl(
                x=xy[m, 0], y=xy[m, 1], mode="markers", name=name,
                marker=dict(size=4, color=PALETTE[c], opacity=0.75),
                customdata=idx, hovertemplate=f"<b>{name}</b><br>test #%{{customdata}}<extra></extra>"))
        fig.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10),
                          title=f"{self.ep_name(e)} · kNN doğruluğu %{self.knn[e]:.1f}",
                          legend=dict(itemsizing="constant"), plot_bgcolor="white",
                          xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
        return fig

    def thumb_map(self, e):
        xy, y = self.coords[e], self.labels[:self.n_test]
        fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=100)
        ax.scatter(xy[:, 0], xy[:, 1], s=2, c=[PALETTE[c] for c in y], alpha=0.25, linewidths=0)
        for i in self.thumb_idx:
            ab = AnnotationBbox(OffsetImage(self.images[i], zoom=0.22), xy[i], frameon=True, pad=0.08,
                                bboxprops=dict(edgecolor=PALETTE[y[i]], linewidth=1.5))
            ax.add_artist(ab)
        ax.set_axis_off()
        ax.set_title(f"Küçük resimli harita · {self.ep_name(e)}", fontsize=11)
        fig.tight_layout()
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img

    def update_map(self, ep_str):
        e = int(ep_str)
        return self.map_figure(e), self.thumb_map(e)

    # ---------------------------------------------------------- tab 2: search
    @staticmethod
    def _views(img):
        """Yüklenen fotoğrafı STL-10'a benzet ve birkaç görünüm üret.

        STL-10 görüntüleri 96x96, düşük çözünürlüklü ve biraz yumuşak. Fotoğrafı kare kırpıp
        96 piksele indiriyoruz, bir kopyasını 64 piksele indirip geri büyüterek yumuşatıyoruz,
        ayrıca ayna görüntüsünü ve biraz yakınlaştırılmış halini ekliyoruz. Bu görünümlerin
        embedding ortalaması tek bir görüntüden daha kararlı bir sorgu verir.
        """
        im = Image.fromarray(img).convert("RGB")
        s = min(im.size)
        l, t = (im.width - s) // 2, (im.height - s) // 2
        sq = im.crop((l, t, l + s, t + s))
        base = sq.resize((96, 96), Image.LANCZOS)
        soft = base.resize((64, 64), Image.LANCZOS).resize((96, 96), Image.BICUBIC)
        m = int(s * 0.1)
        zoom = sq.crop((m, m, s - m, s - m)).resize((96, 96), Image.LANCZOS)
        views = [base, soft, base.transpose(Image.FLIP_LEFT_RIGHT), zoom]
        x = torch.stack([torch.from_numpy(np.array(v)).permute(2, 0, 1) for v in views])
        return x.float() / 255

    @torch.no_grad()
    def encode(self, img, e):
        f = F.normalize(self.backbones[e](normalize(self._views(img))), dim=1)
        return F.normalize(f.mean(0), dim=0)

    def neighbours(self, q, e, k=12, exclude=None):
        sims = self.feats[e] @ q
        if exclude is not None:
            sims[exclude] = -2
        top = sims.topk(k)
        out = [(self.images[i], f"{self.classes[self.labels[i]]} · {s:.3f}")
               for s, i in zip(top.values.tolist(), top.indices.tolist())]
        return out, self.labels[top.indices.numpy()]

    def random_query(self):
        i = int(np.random.randint(self.n_test))
        return self.images[i], i

    def search(self, img, idx, ep_str):
        if img is None:
            return [], [], "Önce bir görüntü yükle ya da 🎲 ile rastgele seç."
        e = int(ep_str)
        res = []
        for enc in (e, 0 if 0 in self.feats else self.epochs[0]):
            if idx is not None:          # dataset image: use the pre-computed feature, skip itself
                q, excl = self.feats[enc][idx], idx
            else:
                if enc not in self.backbones:
                    raise gr.Error(f"{self.ep_name(enc)} için backbone dosyası bulunamadı.")
                q, excl = self.encode(img, enc), None
            gal, labs = self.neighbours(q, enc, exclude=excl)
            res.append((gal, labs))
        if idx is not None:
            y = self.labels[idx]
            info = (f"Sorgu sınıfı: **{self.classes[y]}** — ilk 12 sonuçtan aynı sınıfta olan: "
                    f"seçilen encoder **{(res[0][1] == y).sum()}/12**, "
                    f"rastgele encoder **{(res[1][1] == y).sum()}/12**")
        else:
            info = ("Yüklenen görüntü için en yakın komşular (benzerlik = cosine). "
                    "Fotoğraf STL-10'a benzetilir (96 px, hafif yumuşatma) ve 4 görünümün ortalamasıyla aranır.")
        return res[0][0], res[1][0], info

    # -------------------------------------------------------------------- UI
    def build(self):
        ep_choices = [str(e) for e in self.epochs]
        with gr.Blocks(title="MoCo v2 · STL-10") as ui:
            gr.Markdown("# MoCo v2 · STL-10 — etiketsiz öğrenilen görsel temsiller\n"
                        "ResNet-18, 105k etiketsiz görüntüyle **Momentum Contrast** (kuyruk + momentum "
                        "encoder) ile eğitildi. Etiketler burada sadece renklendirme ve ölçüm için kullanılıyor.")
            with gr.Tab("🗺️ Embedding haritası"):
                ep_map = gr.Radio(ep_choices, value=str(self.final), label="Ön-eğitim epoch'u (0 = rastgele ağ)")
                with gr.Row():
                    plot = gr.Plot(label="UMAP (8.000 test görüntüsü)")
                    thumbs = gr.Image(label="Küçük resimli harita", type="numpy")
                ep_map.change(self.update_map, ep_map, [plot, thumbs])
                ui.load(self.update_map, ep_map, [plot, thumbs])
            with gr.Tab("🔍 Görsel arama"):
                idx_state = gr.State(None)
                with gr.Row():
                    with gr.Column(scale=1):
                        query = gr.Image(label="Sorgu görüntüsü", type="numpy", height=260)
                        rnd = gr.Button("🎲 Rastgele test görüntüsü")
                        ep_s = gr.Radio(ep_choices, value=str(self.final), label="Encoder (epoch)")
                        go_btn = gr.Button("Ara", variant="primary")
                        info = gr.Markdown()
                    with gr.Column(scale=3):
                        g1 = gr.Gallery(label="Seçilen encoder", columns=6, height=330)
                        g2 = gr.Gallery(label="Rastgele encoder (karşılaştırma)", columns=6, height=330)
                rnd.click(self.random_query, None, [query, idx_state]).then(
                    self.search, [query, idx_state, ep_s], [g1, g2, info])
                query.upload(lambda: None, None, idx_state)
                go_btn.click(self.search, [query, idx_state, ep_s], [g1, g2, info])
                ep_s.change(self.search, [query, idx_state, ep_s], [g1, g2, info])
        return ui


def build_demo(assets_path, run_dir):
    return Demo(assets_path, run_dir).build()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="demo_assets.npz")
    ap.add_argument("--run-dir", default="runs/moco_main")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build_demo(a.assets, a.run_dir).launch(share=a.share)
