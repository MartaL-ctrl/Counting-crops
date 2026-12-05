"""YOLO26 bez NMS (głowica one-to-one, ``nms=False``): pewności detekcji na walidacji i teście (analiza dodatkowa).

Po co: sprawdzić, czy zewnętrzne NMS usuwa prawdziwe, nachodzące na siebie kłosy (hipoteza H2). Modele te same co w
ocenie głównej (bez treningu). Skrypt zapisuje tylko pewności detekcji każdego zdjęcia; próg do liczenia dobieramy
POTEM lokalnie, wyłącznie na walidacji (najmniejsze MAE, siatka 0,05–0,95), i stosujemy bez zmian na teście.
Ocena testowa jest analizą po fakcie (modele były już ocenione na teście w trybie z NMS).

Użycie (Colab):
    python nms_free_eval.py --runs yolo26m_default yolo26m_default_seed43 yolo26m_default_seed44 \
        --outputs /content/drive/MyDrive/counting-crops/outputs --data-zip /content/data/gwhd_2021.zip \
        --out /content/drive/MyDrive/counting-crops/extra/bez_nms --allow-test
Wynik: ``<out>/<run>_<split>.npz`` (``index``, ``c<index>`` = pewności, ``head_end2end``); istniejące pliki są pomijane.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.dataset import ZIP_ROOT, load_split


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--data-zip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="tylko pierwsze N zdjęć (krótka próba)")
    p.add_argument("--allow-test", action="store_true", help="policz też test (analiza po fakcie)")
    args = p.parse_args()
    from ultralytics import YOLO

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(args.data_zip)
    splits = ["validation"] + (["test"] if args.allow_test else [])
    for run in args.runs:
        model = YOLO(str(Path(args.outputs) / run / "weights" / "best.pt"))
        imgsz = int((getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 1024))
        for split in splits:
            f = out / f"{run}_{split}.npz"
            if f.exists():
                print(f"jest już {f.name} - pomijam")
                continue
            df = load_split(args.data_zip, split)
            if args.limit:
                df = df.head(args.limit)
            names, arrays = df.image_name.tolist(), {}
            print(f"=== {run}, {split}, nms=False", flush=True)
            for i in range(0, len(names), 8):
                imgs = [Image.open(io.BytesIO(zf.read(ZIP_ROOT + "images/" + n))).convert("RGB") for n in names[i:i + 8]]
                for k, res in enumerate(model.predict(imgs, imgsz=imgsz, conf=0.001, max_det=1000, nms=False, verbose=False)):
                    arrays[f"c{int(df.index[i + k])}"] = res.boxes.conf.cpu().numpy().astype(np.float32)
                if (i + 8) % 400 < 8:
                    print(f"    {min(i + 8, len(names))}/{len(names)}", flush=True)
            e2e = bool(getattr(model.predictor.model, "end2end", False))
            print(f"    głowica end2end (bez NMS) użyta: {e2e}")
            np.savez_compressed(f, index=np.array(df.index), head_end2end=e2e, **arrays)


if __name__ == "__main__":
    main()
