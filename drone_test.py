"""Symulacja zdjęć z większej wysokości (dron): predykcje modeli na POMNIEJSZONYCH zdjęciach, bez treningu.

Po co (analiza uzupełniająca, post hoc; materiał na „dalsze prace”): przy zdjęciach z drona kłos zajmuje mniej pikseli.
Pytanie: czy przy małych kłosach mapa gęstości (CSRNet) odrabia straty względem detektora (YOLO), bo nie musi wyodrębniać
pojedynczych obiektów? Modele są te same (trenowane na zdjęciach 1024 px), niczego nie dobieram ani nie uczę.

Pomniejszenie: zdjęcie 1024 × 1024 zmniejszone f razy (PIL, filtr Lanczosa = uśrednienie jak na matrycy) do boku
S = 8 · round(1024 / f / 8) px (f = 1, 2, 3, 4 → 1024, 512, 344, 256), czyli ten sam fragment pola w mniejszej
rozdzielczości; kłos ma f razy mniej pikseli w każdym wymiarze. Model dostaje zdjęcie w tej rozdzielczości
(bez powiększania z powrotem; powiększenie byłoby testem rozmycia, ``blur_test.py``):
- CSRNet: ten sam potok co w ocenie (normalizacja ImageNet, suma mapy / skala); S podzielne przez 8;
- YOLO: ``predict`` z ``imgsz`` = S zaokrąglone w górę do wielokrotności 32 (letterbox), pewność od 0,001,
  próg liczenia z walidacji przy 1024 px (bez zmian; dobór progu na pomniejszonych zdjęciach byłby strojeniem).
f = 1 to kontrola zgodności z ``predictions_<split>.csv``. Domyślnie zbiór testowy (zgodnie z prośbą: pola nowe);
wynik opisywać jako analizę uzupełniającą, nie wpływa na żaden wybór modelu.

Użycie (PLGrid: ``slurm/drone.sh``):
    python drone_test.py --runs csrnet_geom_scale_cosine_ep120 yolo26m_default --factors 1 2 3 4 \
        --outputs $CC/outputs --data-zip $CC/data/gwhd_2021.zip --out $CC/results/dron --split test
Wynik: ``<out>/<run>_<split>_f<f>.csv`` (index, domain, true_count, pred_count, size_px); istniejące pliki są pomijane.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.dataset import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, ZIP_ROOT, load_split


def side(f: float) -> int:
    return 8 * round(IMAGE_SIZE / f / 8)


def shrunk(zf, name, f):
    im = Image.open(io.BytesIO(zf.read(ZIP_ROOT + "images/" + name))).convert("RGB")
    s = side(f)
    return im if s == IMAGE_SIZE else im.resize((s, s), Image.LANCZOS)


def run_csrnet(ckpt_path, df, zf, f, device):
    from src.model import csrnet_from_checkpoint

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    scale = float(ckpt["config"]["density_scale"])
    net = csrnet_from_checkpoint(ckpt, device).eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    preds = []
    with torch.no_grad():
        for i, name in enumerate(df.image_name):
            a = np.asarray(shrunk(zf, name, f)).copy()
            x = torch.from_numpy(a).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            preds.append(float(net((x - mean) / std).sum()) / scale)
            if (i + 1) % 300 == 0:
                print(f"    {i + 1}/{len(df)}", flush=True)
    return np.array(preds)


def run_yolo(weights, thr, df, zf, f):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    imgsz = 32 * math.ceil(side(f) / 32)
    names, counts = df.image_name.tolist(), []
    for i in range(0, len(names), 8):
        imgs = [shrunk(zf, n, f) for n in names[i:i + 8]]
        for res in model.predict(imgs, imgsz=imgsz, conf=0.001, max_det=1000, verbose=False):
            counts.append(int((res.boxes.conf.cpu().numpy() >= thr).sum()))
        if (i + 8) % 400 < 8:
            print(f"    {min(i + 8, len(names))}/{len(names)}", flush=True)
    return np.array(counts, dtype=float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--factors", nargs="+", type=float, default=[1, 2, 3, 4])
    p.add_argument("--split", default="test", choices=["validation", "test"])
    p.add_argument("--outputs", required=True, help="katalog z folderami modeli")
    p.add_argument("--data-zip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="tylko pierwsze N zdjęć (krótka próba)")
    args = p.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    outputs = Path(args.outputs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_split(args.data_zip, args.split)
    if args.limit:
        df = df.head(args.limit)
    zf = zipfile.ZipFile(args.data_zip)
    for run in args.runs:
        yolo_w = outputs / run / "weights" / "best.pt"
        for f in args.factors:
            dst = out / f"{run}_{args.split}_f{f:g}.csv"
            if dst.exists():
                print(f"jest już {dst.name} - pomijam")
                continue
            print(f"=== {run}, {args.split}, pomniejszenie ×{f:g} ({side(f)} px)", flush=True)
            if yolo_w.exists():
                thr = json.loads((outputs / run / "eval_validation" / "conf_threshold.json").read_text())["threshold"]
                pred = run_yolo(yolo_w, thr, df, zf, f)
            else:
                pred = run_csrnet(outputs / run / "best.pt", df, zf, f, device)
            res = pd.DataFrame({"index": df.index, "domain": df.domain.to_numpy(), "true_count": df["count"].to_numpy(),
                                "pred_count": pred, "size_px": side(f)})
            if f == 1:
                ref = outputs / run / f"eval_{args.split}" / f"predictions_{args.split}.csv"
                if ref.exists():
                    r = pd.read_csv(ref).set_index("index").loc[res["index"]]
                    print(f"    kontrola ×1: maks. różnica względem {ref.name} = {np.abs(r.pred_count.to_numpy() - pred).max():.4f}")
            res.to_csv(dst, index=False)
            print(f"    MAE = {np.abs(res.pred_count - res.true_count).mean():.3f} -> {dst.name}", flush=True)


if __name__ == "__main__":
    main()
