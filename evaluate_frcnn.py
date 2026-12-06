"""Ocena Faster R-CNN (``train_frcnn.py``) w liczeniu kłosów: te same pliki i metryki co ``evaluate_yolo.py``.

Walidacja: pewności detekcji wszystkich zdjęć, wybór progu do liczenia (najmniejsze MAE, siatka 0,05–0,95),
``conf_threshold.json``. Test: próg z walidacji (``--threshold-from``), raz, z ``--allow-test``. mAP nie jest liczone.

Użycie:
    python evaluate_frcnn.py --weights outputs/frcnn_r50fpn_v2/model.pt --data-zip <zip>
    python evaluate_frcnn.py --weights outputs/frcnn_r50fpn_v2/model.pt --data-zip <zip> --split test --allow-test \
        --threshold-from outputs/frcnn_r50fpn_v2/eval_validation/conf_threshold.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate import METRIC_FIELDS, count_group_edges, group_labels, summarize
from evaluate_yolo import PRED_FIELDS, THRESHOLDS
from src.dataset import load_split
from src.frcnn import GWHDDetection, build_model, collate
from src.yolo_utils import best_threshold, counts_at_threshold, threshold_sweep
from train import resolve, write_csv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--threshold-from")
    p.add_argument("--data-zip", required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--n-groups", type=int, default=3)
    p.add_argument("--limit", type=int, help="tylko pierwsze N zdjęć (próba)")
    args = p.parse_args()
    if args.split == "test" and not args.allow_test:
        p.error("zbiór testowy tylko do końcowej oceny - dodaj --allow-test")
    if args.split == "test" and not args.threshold_from:
        p.error("podaj próg z walidacji: --threshold-from .../eval_validation/conf_threshold.json")

    weights = resolve(args.weights)
    data_zip = resolve(args.data_zip)
    out_dir = weights.parent / f"eval_{args.split}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=False)["model"])

    df = load_split(data_zip, args.split)
    if args.limit:
        df = df.head(args.limit)
    ds = GWHDDetection(data_zip, args.split, indices=df.index)
    out_dir.mkdir(parents=True, exist_ok=True)
    edges = count_group_edges(data_zip, args.n_groups)
    labels = group_labels(edges)

    conf, start = {}, time.time()
    with torch.no_grad():
        for images, _, idx in DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2, collate_fn=collate):
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                outs = model([im.to(device) for im in images])
            for i, o in zip(idx, outs):
                conf[i] = o["scores"].float().cpu().numpy()
            if len(conf) % 200 < args.batch:
                print(f"  {len(conf)}/{len(ds)} ({(time.time() - start) / 60:.1f} min)", flush=True)
    c_list = [conf[int(i)] for i in df.index]
    if any(len(c) >= 1000 for c in c_list):
        print("UWAGA: część zdjęć osiągnęła limit 1000 detekcji")
    np.savez_compressed(out_dir / f"confidences_{args.split}.npz", **{str(i): c for i, c in zip(df.index, c_list)})
    true = df["count"].to_numpy()

    if args.threshold_from:
        threshold = json.loads(resolve(args.threshold_from).read_text(encoding="utf-8"))["threshold"]
        source = f"z oceny walidacyjnej: {args.threshold_from}"
    else:
        sweep = threshold_sweep(c_list, true, THRESHOLDS)
        write_csv(out_dir / "threshold_sweep.csv", sweep, ["threshold", "mae", "rmse", "mean_error"])
        threshold, source = best_threshold(sweep), "najmniejsze MAE na zbiorze walidacyjnym (siatka 0,05-0,95)"
    (out_dir / "conf_threshold.json").write_text(json.dumps({
        "threshold": threshold, "source": source, "split": args.split, "weights": str(weights), "model": "fasterrcnn_resnet50_fpn_v2",
        "nms_iou": 0.5, "max_det": 1000}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Próg pewności: {threshold:.2f} ({source})")

    pred = counts_at_threshold(c_list, threshold)
    rows = []
    for (idx, row), pc in zip(df.iterrows(), pred):
        err = float(pc) - float(row["count"])
        rows.append({"index": idx, "image_name": row["image_name"], "domain": row["domain"], "true_count": float(row["count"]),
                     "pred_count": float(pc), "error": err, "abs_error": abs(err),
                     "group": labels[int(np.searchsorted(edges, row["count"], side="left"))]})
    metrics = summarize(rows, "all", None) + summarize(rows, "domain", "domain") + summarize(rows, "group", "group", labels)
    write_csv(out_dir / f"predictions_{args.split}.csv", rows, PRED_FIELDS)
    write_csv(out_dir / f"metrics_{args.split}.csv", metrics, METRIC_FIELDS)
    (out_dir / "count_groups.json").write_text(json.dumps({"edges": edges, "labels": labels, "split": args.split}, indent=2), encoding="utf-8")
    for m in metrics:
        print(f"{m['scope']:>6} | {m['name']:<14} | n={m['n_images']:5d} | MAE {m['mae']:7.2f} | RMSE {m['rmse']:7.2f} | śr. błąd {m['mean_error']:+7.2f}")
    print("Wyniki:", out_dir)


if __name__ == "__main__":
    main()
