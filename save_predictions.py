"""Zapis map gęstości CSRNet i detekcji YOLO dla całego podziału (do analiz: GAME, ujemna masa, galeria błędów).

To NIE jest nowa ocena modelu: te same wagi i ten sam sposób predykcji co w ``evaluate.py`` / ``evaluate_yolo.py``,
zapisane w pełniejszej postaci (mapa zamiast samej sumy, ramki zamiast samej liczby). Skrypt sprawdza, czy sumy map
i liczby detekcji zgadzają się z zapisanymi wcześniej ``predictions_<split>.csv``.

Użycie:
    python save_predictions.py --run csrnet_geom_scale_cosine_ep120                      # walidacja
    python save_predictions.py --run yolo26m_default
    python save_predictions.py --run csrnet_geom_scale_cosine_ep120 --split test --allow-test

Wyniki w ``outputs/<run>/eval_<split>/``:
    maps_<split>.npz        - CSRNet: ``pred`` (N, 128, 128) i ``gt`` (N, 128, 128) w jednostkach kłosów, ``index``
    detections_<split>.npz  - YOLO: dla każdego obrazu ramki xyxy i pewności (klucze ``b<index>``, ``c<index>``),
                              ``threshold`` (próg z walidacji, ``conf_threshold.json``)
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from evaluate import LOCAL_DATA_ZIP
from src.dataset import GWHDDensityDataset, ZIP_ROOT, load_split
from src.density import density_map, downsample_density
from train import resolve

OUTPUTS = resolve("outputs")  # można zmienić opcją --outputs (np. katalog wyników na Dysku Google w Colabie)


def save_csrnet(run: str, split: str, data_zip: Path, out: Path) -> None:
    import torch

    from src.model import CSRNet
    from src.utils import load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(OUTPUTS / run / "best.pt", map_location=device)
    cfg = ckpt["config"]
    model = CSRNet(pretrained=False).to(device).eval()
    model.load_state_dict(ckpt["model"])
    ds = GWHDDensityDataset(data_zip, split, sigma=cfg["sigma"], crop_size=None, downsample=cfg["downsample"],
                            kernel=cfg.get("kernel", "fixed"), box_sigma_factor=cfg.get("box_sigma_factor", 0.25))
    scale = float(cfg["density_scale"])
    preds, gts, idx = [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            s = ds[i]
            preds.append(model(s["image"].unsqueeze(0).to(device))[0, 0].cpu().numpy().astype(np.float32) / scale)
            gts.append(s["density"][0].numpy().astype(np.float32))
            idx.append(int(s["index"]))
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(ds)}", flush=True)
    pred, gt = np.stack(preds), np.stack(gts)
    np.savez_compressed(out / f"maps_{split}.npz", pred=pred, gt=gt, index=np.array(idx))
    print(f"zapisano {out / f'maps_{split}.npz'}")
    csv_path = out / f"predictions_{split}.csv"
    if not csv_path.exists():
        print(f"brak {csv_path} - pomijam porównanie z CSV (sprawdzisz po skopiowaniu pliku na laptopa)")
        return
    csv = pd.read_csv(csv_path).set_index("index").loc[idx]
    diff = np.abs(pred.sum(axis=(1, 2)) - csv.pred_count.to_numpy()).max()
    gt_diff = np.abs(gt.sum(axis=(1, 2)) - csv.true_count.to_numpy()).max()
    print(f"maks. różnica sumy mapy vs CSV: {diff:.4f} | GT: {gt_diff:.4f}")
    if diff > 0.05 or gt_diff > 1e-3:
        raise SystemExit("UWAGA: sumy nie zgadzają się z predictions CSV - sprawdź checkpoint/podział")


def save_yolo(run: str, split: str, data_zip: Path, out: Path) -> None:
    from ultralytics import YOLO

    model = YOLO(str(OUTPUTS / run / "weights" / "best.pt"))
    imgsz = int((getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 1024))
    thr_file = OUTPUTS / run / "eval_validation" / "conf_threshold.json"
    threshold = json.loads(thr_file.read_text(encoding="utf-8"))["threshold"]
    df = load_split(data_zip, split)
    arrays, counts = {}, []
    with zipfile.ZipFile(data_zip) as zf:
        names = df.image_name.tolist()
        for i in range(0, len(names), 8):
            imgs = [Image.open(io.BytesIO(zf.read(ZIP_ROOT + "images/" + n))).convert("RGB") for n in names[i:i + 8]]
            for k, res in enumerate(model.predict(imgs, imgsz=imgsz, conf=0.001, max_det=1000, verbose=False)):
                j = int(df.index[i + k])
                conf = res.boxes.conf.cpu().numpy().astype(np.float32)
                arrays[f"b{j}"] = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                arrays[f"c{j}"] = conf
                counts.append(int((conf >= threshold).sum()))
            if (i + 8) % 200 < 8:
                print(f"  {min(i + 8, len(names))}/{len(names)}", flush=True)
    np.savez_compressed(out / f"detections_{split}.npz", threshold=threshold, **arrays)
    csv_path = out / f"predictions_{split}.csv"
    if not csv_path.exists():
        print(f"zapisano {out / f'detections_{split}.npz'} | brak {csv_path} - pomijam porównanie z CSV")
        return
    csv = pd.read_csv(csv_path).set_index("index").loc[df.index]
    n_diff = int((np.array(counts) != csv.pred_count.to_numpy()).sum())
    print(f"zapisano {out / f'detections_{split}.npz'} | próg {threshold} | obrazy z inną liczbą niż w CSV: {n_diff}")
    if n_diff:
        print("UWAGA: liczby detekcji różnią się od CSV (inna wersja biblioteki albo sprzęt?) - sprawdź przed analizą")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="nazwa katalogu w outputs/, np. csrnet_geom_scale_cosine_ep120")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--allow-test", action="store_true", help="wymagane dla --split test (model już oceniony na teście)")
    parser.add_argument("--data-zip", default=LOCAL_DATA_ZIP)
    parser.add_argument("--outputs", help="katalog z folderami modeli (domyślnie outputs/ w repozytorium)")
    args = parser.parse_args()
    global OUTPUTS
    if args.outputs:
        OUTPUTS = Path(args.outputs)
    if args.split == "test" and not args.allow_test:
        parser.error("dla testu dodaj --allow-test (zapis predykcji modelu już ocenionego na teście, bez nowych decyzji)")

    out = OUTPUTS / args.run / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    data_zip = resolve(args.data_zip)
    if (OUTPUTS / args.run / "weights" / "best.pt").exists():
        save_yolo(args.run, args.split, data_zip, out)
    else:
        save_csrnet(args.run, args.split, data_zip, out)


if __name__ == "__main__":
    main()
