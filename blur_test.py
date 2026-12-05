"""Test wrażliwości na rozmycie: predykcje modeli na sztucznie rozmytych zdjęciach WALIDACYJNYCH.

Po co: sprawdzenie hipotezy, że CSRNet opiera liczenie na drobnej teksturze kłosa, a YOLO na kształcie obiektu
(notebook 17: pola, w których YOLO wygrywa, mają miękkie, mało ostre zdjęcia). Tylko walidacja, bez treningu.

Rozmycie: filtr Gaussa na pełnym zdjęciu 1024 × 1024 przed predykcją (PIL ``ImageFilter.GaussianBlur``,
promień = odchylenie standardowe σ w pikselach). σ = 0 to zdjęcie oryginalne (kontrola zgodności z
``predictions_validation.csv``). CSRNet: ten sam potok co w ocenie (normalizacja ImageNet, suma mapy / skala).
YOLO: ``model.predict`` jak w ``save_predictions.py`` (pewność od 0,001, liczenie z progiem z walidacji).

Użycie (Colab):
    python blur_test.py --runs csrnet_geom_scale_cosine_ep120 yolo26m_default --sigmas 0 1 2 3 4 \
        --outputs /content/drive/MyDrive/counting-crops/outputs --data-zip /content/data/gwhd_2021.zip \
        --out /content/drive/MyDrive/counting-crops/extra/rozmycie
Wynik: ``<out>/<run>_sigma<σ>.csv`` (index, domain, group, true_count, pred_count); już istniejące pliki są pomijane,
więc po rozłączeniu Colaba wystarczy uruchomić ponownie.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, ZIP_ROOT, load_split


def blurred(zf, name, sigma):
    im = Image.open(io.BytesIO(zf.read(ZIP_ROOT + "images/" + name))).convert("RGB")
    return im.filter(ImageFilter.GaussianBlur(radius=sigma)) if sigma > 0 else im


def run_csrnet(ckpt_path, df, zf, sigma, device):
    from src.model import CSRNet

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    scale = float(ckpt["config"]["density_scale"])
    net = CSRNet(pretrained=False).to(device).eval()
    net.load_state_dict(ckpt["model"])
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    preds = []
    with torch.no_grad():
        for i, name in enumerate(df.image_name):
            a = np.asarray(blurred(zf, name, sigma)).copy()
            x = torch.from_numpy(a).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            preds.append(float(net((x - mean) / std).sum()) / scale)
            if (i + 1) % 300 == 0:
                print(f"    {i + 1}/{len(df)}", flush=True)
    return np.array(preds)


def run_yolo(weights, thr, df, zf, sigma):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    imgsz = int((getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 1024))
    names, counts = df.image_name.tolist(), []
    for i in range(0, len(names), 8):
        imgs = [blurred(zf, n, sigma) for n in names[i:i + 8]]
        for res in model.predict(imgs, imgsz=imgsz, conf=0.001, max_det=1000, verbose=False):
            counts.append(int((res.boxes.conf.cpu().numpy() >= thr).sum()))
        if (i + 8) % 400 < 8:
            print(f"    {min(i + 8, len(names))}/{len(names)}", flush=True)
    return np.array(counts, dtype=float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--sigmas", nargs="+", type=float, default=[0, 1, 2, 3, 4])
    p.add_argument("--outputs", required=True, help="katalog z folderami modeli")
    p.add_argument("--data-zip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="tylko pierwsze N zdjęć (krótka próba)")
    args = p.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    outputs = Path(args.outputs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_split(args.data_zip, "validation")
    if args.limit:
        df = df.head(args.limit)
    zf = zipfile.ZipFile(args.data_zip)
    for run in args.runs:
        yolo_w = outputs / run / "weights" / "best.pt"
        for sigma in args.sigmas:
            f = out / f"{run}_sigma{sigma:g}.csv"
            if f.exists():
                print(f"jest już {f.name} - pomijam")
                continue
            print(f"=== {run}, σ = {sigma:g}", flush=True)
            if yolo_w.exists():
                thr = json.loads((outputs / run / "eval_validation" / "conf_threshold.json").read_text())["threshold"]
                pred = run_yolo(yolo_w, thr, df, zf, sigma)
            else:
                pred = run_csrnet(outputs / run / "best.pt", df, zf, sigma, device)
            res = pd.DataFrame({"index": df.index, "domain": df.domain.to_numpy(), "true_count": df["count"].to_numpy(),
                                "pred_count": pred})
            if sigma == 0:
                ref = outputs / run / "eval_validation" / "predictions_validation.csv"
                if ref.exists():
                    r = pd.read_csv(ref).set_index("index").loc[res["index"]]
                    print(f"    kontrola σ = 0: maks. różnica względem predictions_validation.csv = "
                          f"{np.abs(r.pred_count.to_numpy() - pred).max():.4f}")
            res.to_csv(f, index=False)
            print(f"    MAE = {np.abs(res.pred_count - res.true_count).mean():.3f} -> {f.name}", flush=True)


if __name__ == "__main__":
    main()
