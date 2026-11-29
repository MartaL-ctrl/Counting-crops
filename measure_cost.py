"""Koszt obliczeniowy CSRNet i YOLO: liczba parametrów, GFLOPs i czas wnioskowania na jedno zdjęcie 1024×1024.

Czas mierzony na tym samym GPU dla obu modeli: 100 zdjęć z **walidacji** (zbiór testowy niepotrzebny do
mierzenia czasu), batch 1, 10 zdjęć rozgrzewki, ``torch.cuda.synchronize()`` przed odczytem zegara.
Zdjęcia są wczytane do pamięci wcześniej, więc czas nie obejmuje odczytu z dysku.

- CSRNet: zdjęcie (numpy) → tensor + normalizacja → sieć → suma mapy (cały potok liczenia);
- YOLO: ``model.predict`` z tymi samymi ustawieniami co przy liczeniu (imgsz 1024, próg z walidacji, NMS IoU 0,5)
  → liczba ramek; osobno czasy Ultralytics: przygotowanie / sieć / NMS.

Użycie (Colab, GPU):
    python measure_cost.py --csrnet outputs/csrnet_geom_scale_cosine_ep120/best.pt \
        --yolo outputs/yolo26m_default/weights/best.pt --data-zip /content/data/gwhd_2021.zip
Wynik: tabela na ekranie i ``results/analysis/koszt_pomiar.csv`` (albo ścieżka z ``--out``).
"""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, ZIP_ROOT, load_split
from src.model import CSRNet


def gflops(model, x) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9  # mnożenie i dodawanie liczone osobno (2 × MAC), tak samo jak GFLOPs w Ultralytics


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csrnet", required=True)
    p.add_argument("--yolo", required=True)
    p.add_argument("--data-zip", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--out", default="results/analysis/koszt_pomiar.csv")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("urządzenie:", gpu)

    df = load_split(args.data_zip, "validation").sample(n=args.n + args.warmup, random_state=0)
    with zipfile.ZipFile(args.data_zip) as zf:
        imgs = [np.asarray(Image.open(io.BytesIO(zf.read(ZIP_ROOT + "images/" + n))).convert("RGB"))
                for n in df.image_name]
    assert all(im.shape[:2] == (1024, 1024) for im in imgs)

    rows = []
    # --- CSRNet ---
    ckpt = torch.load(args.csrnet, map_location=device, weights_only=False)
    scale = float(ckpt["config"]["density_scale"])
    net = CSRNet(pretrained=False).to(device).eval()
    net.load_state_dict(ckpt["model"])
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def csr_count(im):
        x = torch.from_numpy(im.copy()).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = (x - mean) / std
        return float(net(x).sum()) / scale

    times = []
    with torch.no_grad():
        for i, im in enumerate(imgs):
            sync(device); t0 = time.perf_counter()
            csr_count(im)
            sync(device)
            if i >= args.warmup:
                times.append(time.perf_counter() - t0)
    flops = gflops(net, torch.zeros(1, 3, 1024, 1024, device=device))
    rows.append({"model": "CSRNet", "parametry": sum(q.numel() for q in net.parameters()), "GFLOPs (1024×1024)": flops,
                 "czas ms (średnia)": 1000 * np.mean(times), "czas ms (mediana)": 1000 * np.median(times),
                 "czas ms (sd)": 1000 * np.std(times, ddof=1), "zdjęć/s": 1 / np.mean(times), "GPU": gpu})
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- YOLO ---
    from ultralytics import YOLO

    yolo = YOLO(args.yolo)
    thr_file = Path(args.yolo).parent.parent / "eval_validation" / "conf_threshold.json"
    thr = json.loads(thr_file.read_text(encoding="utf-8"))["threshold"]
    times, speed = [], []
    for i, im in enumerate(imgs):
        sync(device); t0 = time.perf_counter()
        res = yolo.predict(im[:, :, ::-1], imgsz=1024, conf=thr, iou=0.5, max_det=1000, verbose=False)[0]
        int(len(res.boxes))
        sync(device)
        if i >= args.warmup:
            times.append(time.perf_counter() - t0)
            speed.append(res.speed)
    sp = pd.DataFrame(speed).mean()
    fused = yolo.model.fuse() if hasattr(yolo.model, "fuse") else yolo.model
    yflops = gflops(fused.to(device).eval(), torch.zeros(1, 3, 1024, 1024, device=device))
    rows.append({"model": "YOLO26m", "parametry": sum(q.numel() for q in fused.parameters()), "GFLOPs (1024×1024)": yflops,
                 "czas ms (średnia)": 1000 * np.mean(times), "czas ms (mediana)": 1000 * np.median(times),
                 "czas ms (sd)": 1000 * np.std(times, ddof=1), "zdjęć/s": 1 / np.mean(times), "GPU": gpu,
                 "Ultralytics: przygotowanie ms": sp["preprocess"], "Ultralytics: sieć ms": sp["inference"],
                 "Ultralytics: NMS ms": sp["postprocess"]})

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(out.round(2).T)
    print("zapisano:", args.out)


if __name__ == "__main__":
    main()
