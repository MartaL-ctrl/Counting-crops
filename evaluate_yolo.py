"""Ewaluacja YOLO: liczba kłosów per obraz (MAE, RMSE - w tym samym formacie i grupach co
CSRNet w evaluate.py) oraz, osobno, jakość detekcji (mAP).

Liczba kłosów = liczba detekcji z pewnością >= próg. Próg wybieramy na ZBIORZE WALIDACYJNYM
(najmniejsze MAE w siatce 0,05-0,95), a dla testu podajemy próg z walidacji - nigdy nie
dobieramy go na teście.

Użycie:
    python evaluate_yolo.py --weights outputs/<run>/weights/best.pt
    python evaluate_yolo.py --weights outputs/<run>/weights/best.pt --map-data /content/yolo_data/data.yaml
    python evaluate_yolo.py --weights outputs/<run>/weights/best.pt --split test --allow-test \\
        --threshold-from outputs/<run>/eval_validation/conf_threshold.json

Obrazy są czytane prosto z ZIP-a (jak w CSRNet), więc liczenie kłosów nie wymaga
rozpakowanego zbioru. mAP (``--map-data``) liczy walidator Ultralytics na zbiorze
z ``prepare_yolo.py``.

Wyniki w ``<katalog runu>/eval_<split>/`` (albo ``--out``):
    predictions_<split>.csv, metrics_<split>.csv, count_groups.json - jak w evaluate.py
    confidences_<split>.npz  - pewności wszystkich detekcji per obraz (klucz = index)
    threshold_sweep.csv      - (walidacja) MAE/RMSE dla każdego progu
    conf_threshold.json      - użyty próg i skąd pochodzi
    map_<split>.json         - (z --map-data) precision, recall, mAP50, mAP50-95
"""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import LOCAL_DATA_ZIP, METRIC_FIELDS, count_group_edges, group_labels, summarize
from src.dataset import IMAGE_SIZE, ZIP_ROOT, load_split
from src.yolo_utils import best_threshold, counts_at_threshold, threshold_sweep
from train import resolve, write_csv

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
PRED_CONF = 0.001  # zapisujemy prawie wszystkie detekcje, próg liczenia stosujemy później
PRED_FIELDS = ["index", "image_name", "domain", "true_count", "pred_count", "error", "abs_error", "group"]


def predict_confidences(model, zip_path: Path, image_names: list[str], imgsz: int, iou: float | None,
                        max_det: int, batch: int) -> list[np.ndarray]:
    """Pewności detekcji (po NMS) dla każdego obrazu, w kolejności ``image_names``."""
    kwargs = {"imgsz": imgsz, "conf": PRED_CONF, "max_det": max_det, "verbose": False}
    if iou is not None:
        kwargs["iou"] = iou
    out: list[np.ndarray] = []
    start = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        for i in range(0, len(image_names), batch):
            imgs = [Image.open(io.BytesIO(zf.read(ZIP_ROOT + "images/" + n))).convert("RGB")
                    for n in image_names[i:i + batch]]
            for res in model.predict(imgs, **kwargs):
                out.append(res.boxes.conf.cpu().numpy().astype(np.float32))
            done = len(out)
            if done % 50 < batch or done == len(image_names):
                left = (time.time() - start) / done * (len(image_names) - done) / 60
                print(f"{time.strftime('%H:%M')}  {done}/{len(image_names)} obrazów, zostało ok. {left:.0f} min",
                      flush=True)
    if any(len(c) >= max_det for c in out):
        print(f"UWAGA: część obrazów osiągnęła max_det={max_det} - zwiększ --max-det")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="np. outputs/<run>/weights/best.pt")
    parser.add_argument("--split", choices=["validation", "test", "known_test"], default="validation",
                        help="known_test = test znanych pól (część zbioru uczącego z --indices-file)")
    parser.add_argument("--indices-file", help="dla known_test: plik podziału, np. splits/known_fields_seed42.json")
    parser.add_argument("--allow-test", action="store_true", help="wymagane dla --split test")
    parser.add_argument("--data-zip", help=f"archiwum GWHD 2021 (domyślnie /content/data/... albo {LOCAL_DATA_ZIP})")
    parser.add_argument("--conf", type=float, help="stały próg pewności (zamiast wyboru na walidacji)")
    parser.add_argument("--threshold-from", help="conf_threshold.json z oceny walidacyjnej (wymagane dla testu)")
    parser.add_argument("--imgsz", type=int, help="rozmiar wejścia (domyślnie ten z treningu)")
    parser.add_argument("--iou", type=float, help="próg IoU w NMS (domyślnie wartość Ultralytics)")
    parser.add_argument("--max-det", type=int, default=1000, help="maks. liczba detekcji na obraz")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--n-groups", type=int, default=3)
    parser.add_argument("--map-data", help="data.yaml z prepare_yolo.py - policz też mAP")
    parser.add_argument("--out", help="katalog wyników (domyślnie <katalog runu>/eval_<split>)")
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        parser.error("zbiór testowy tylko do końcowej oceny - dodaj --allow-test, jeśli to ten moment")
    if args.split in ("test", "known_test") and args.conf is None and not args.threshold_from:
        parser.error("podaj próg z walidacji: --threshold-from .../eval_validation/conf_threshold.json")
    if (args.split == "known_test") != bool(args.indices_file):
        parser.error("--split known_test wymaga --indices-file (i odwrotnie)")
    if args.split == "known_test" and args.map_data:
        parser.error("mAP dla known_test nie jest liczone (tylko liczba kłosów) - pomiń --map-data")

    from ultralytics import YOLO

    weights = resolve(args.weights)
    data_zip = Path(args.data_zip) if args.data_zip else Path("/content/data/gwhd_2021.zip")
    if not data_zip.exists():
        data_zip = resolve(LOCAL_DATA_ZIP)
    run_dir = weights.parent.parent if weights.parent.name == "weights" else weights.parent
    out_dir = resolve(args.out) if args.out else run_dir / f"eval_{args.split}"

    model = YOLO(str(weights))
    train_args = (getattr(model, "ckpt", None) or {}).get("train_args", {})
    imgsz = args.imgsz or int(train_args.get("imgsz", IMAGE_SIZE))

    if args.split == "known_test":  # obrazy ze zbioru uczącego, których model nie widział w treningu
        split_file = json.loads(resolve(args.indices_file).read_text(encoding="utf-8"))
        cfg_path = run_dir / "config.yaml"
        import yaml
        train_used = yaml.safe_load(cfg_path.read_text(encoding="utf-8")).get("train_indices_file") if cfg_path.exists() else None
        if not train_used:
            parser.error("ten model był trenowany na całym zbiorze uczącym (brak train_indices_file w config.yaml)")
        if set(split_file["known_test"]) & set(json.loads(resolve(train_used).read_text(encoding="utf-8"))["train"]):
            parser.error("obrazy known_test były w treningu tego modelu (inny plik podziału?)")
        df = load_split(data_zip, "train").loc[split_file["known_test"]]
    else:
        df = load_split(data_zip, args.split)
    out_dir.mkdir(parents=True, exist_ok=True)  # dopiero po sprawdzeniach argumentów
    edges = count_group_edges(data_zip, args.n_groups)
    labels = group_labels(edges)
    print(f"{args.split}: {len(df)} obrazów | imgsz {imgsz} | wagi: {weights}")
    print("Progi grup (kwantyle train):", ", ".join(f"{e:g}" for e in edges), "->", labels)

    conf = predict_confidences(model, data_zip, df["image_name"].tolist(), imgsz, args.iou, args.max_det, args.batch)
    np.savez_compressed(out_dir / f"confidences_{args.split}.npz", **{str(i): c for i, c in zip(df.index, conf)})
    true = df["count"].to_numpy()

    # --- próg pewności ---
    if args.conf is not None:
        threshold, source = args.conf, "podany ręcznie (--conf)"
    elif args.threshold_from:
        threshold = json.loads(resolve(args.threshold_from).read_text(encoding="utf-8"))["threshold"]
        source = f"z oceny walidacyjnej: {args.threshold_from}"
    else:
        sweep = threshold_sweep(conf, true, THRESHOLDS)
        write_csv(out_dir / "threshold_sweep.csv", sweep, ["threshold", "mae", "rmse", "mean_error"])
        threshold, source = best_threshold(sweep), "najmniejsze MAE na zbiorze walidacyjnym (siatka 0,05-0,95)"
    ref = counts_at_threshold(conf, 0.25) - true  # dla porównania: domyślny próg predykcji Ultralytics
    pargs = model.predictor.args  # faktycznie użyte ustawienia predykcji (także domyślne wartości Ultralytics)
    (out_dir / "conf_threshold.json").write_text(json.dumps({
        "threshold": threshold, "source": source, "split": args.split, "weights": str(weights), "imgsz": imgsz,
        "iou": pargs.iou, "nms": pargs.nms, "head_end2end": bool(getattr(model.predictor.model, "end2end", False)),
        "max_det": args.max_det, "mae_at_0.25": float(np.abs(ref).mean()),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Próg pewności: {threshold:.2f} ({source})")

    # --- liczba kłosów: te same pliki i metryki co CSRNet ---
    pred = counts_at_threshold(conf, threshold)
    rows = []
    for (idx, row), p in zip(df.iterrows(), pred):
        err = float(p) - float(row["count"])
        rows.append({"index": idx, "image_name": row["image_name"], "domain": row["domain"],
                     "true_count": float(row["count"]), "pred_count": float(p), "error": err, "abs_error": abs(err),
                     "group": labels[int(np.searchsorted(edges, row["count"], side="left"))]})
    metrics = summarize(rows, "all", None) + summarize(rows, "domain", "domain") + summarize(rows, "group", "group", labels)
    write_csv(out_dir / f"predictions_{args.split}.csv", rows, PRED_FIELDS)
    write_csv(out_dir / f"metrics_{args.split}.csv", metrics, METRIC_FIELDS)
    (out_dir / "count_groups.json").write_text(json.dumps({
        "edges": edges, "labels": labels, "rule": "prog[g-1] < true_count <= prog[g]",
        "source": "kwantyle liczby kłosów w całym zbiorze uczącym", "n_groups": args.n_groups,
        "checkpoint": str(weights), "split": args.split,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    for m in metrics:
        print(f"{m['scope']:>6} | {m['name']:<14} | n={m['n_images']:5d} | MAE {m['mae']:7.2f} | "
              f"RMSE {m['rmse']:7.2f} | śr. błąd {m['mean_error']:+7.2f}")

    # --- jakość detekcji (osobno od liczenia) ---
    if args.map_data:
        val = model.val(data=args.map_data, split={"validation": "val", "test": "test"}[args.split], imgsz=imgsz,
                        batch=args.batch, max_det=args.max_det, plots=False, project=str(out_dir), name="map",
                        exist_ok=True, verbose=False)
        box = val.box
        det = {"precision": float(box.mp), "recall": float(box.mr), "map50": float(box.map50),
               "map50_95": float(box.map), "imgsz": imgsz, "max_det": args.max_det}
        (out_dir / f"map_{args.split}.json").write_text(json.dumps(det, indent=2), encoding="utf-8")
        print("Detekcja:", ", ".join(f"{k} {v:.4f}" for k, v in det.items() if isinstance(v, float)))
    print("Wyniki:", out_dir)


if __name__ == "__main__":
    main()
