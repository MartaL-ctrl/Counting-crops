"""Trening detektora YOLO (Ultralytics) na GWHD 2021 przygotowanym przez ``prepare_yolo.py``.

Użycie (Colab: notebooks/colab_train_yolo.ipynb):
    python train_yolo.py --config configs/colab_yolo26m_default.yaml

Wznawianie: jeśli w ``<output_dir>/<run_name>/weights/last.pt`` jest checkpoint, trening jest
wznawiany od niego (``resume=True``; Ultralytics odtwarza wtedy wszystkie ustawienia z checkpointu).

Wyniki (zapisuje Ultralytics) w ``<output_dir>/<run_name>/``:
    weights/best.pt, weights/last.pt  - najlepszy (wg fitness = 0,9·mAP50-95 + 0,1·mAP50 na walidacji)
                                        i ostatni checkpoint
    results.csv                       - straty i mAP walidacji po każdej epoce
    args.yaml                         - pełna lista użytych ustawień (także domyślnych)
oraz z tego skryptu: config.yaml (kopia konfiguracji) i versions.txt (wersje bibliotek, GPU).
"""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import yaml

# Klucze konfiguracji przekazywane bez zmian do model.train() (poza sekcją augmentation).
TRAIN_KEYS = ("imgsz", "epochs", "patience", "batch", "workers", "seed", "deterministic", "optimizer",
              "lr0", "cos_lr", "max_det", "cache")


def write_versions(run_dir: Path) -> None:
    import torch
    import ultralytics

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "brak GPU"
    lines = [f"python {platform.python_version()}", f"ultralytics {ultralytics.__version__}",
             f"torch {torch.__version__}", f"gpu {gpu}"]
    (run_dir / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(" | ".join(lines))


def subset_data_yaml(yolo_dir: Path, split_file: Path) -> Path:
    """data.yaml z treningiem ograniczonym do obrazów ``train`` z pliku podziału (walidacja bez zmian).

    Używane w eksperymencie „znane vs nowe pola”: trening na 80% zbioru uczącego; obrazy ``known_test``
    nie trafiają do listy treningowej.
    """
    import csv
    import json

    split = json.loads(split_file.read_text(encoding="utf-8"))
    keep = set(split["train"])
    with open(yolo_dir / "train_index.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    paths = [str((yolo_dir / "images" / r["yolo_file"]).resolve()) for r in rows if int(r["index"]) in keep]
    if len(paths) != len(keep):
        raise ValueError(f"{len(keep)} obrazów w podziale, a w zbiorze YOLO znaleziono {len(paths)}")
    name = split_file.stem
    (yolo_dir / f"train_{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    data = yaml.safe_load((yolo_dir / "data.yaml").read_text(encoding="utf-8"))
    data["train"] = f"train_{name}.txt"
    out = yolo_dir / f"data_{name}.yaml"
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"trening na podzbiorze {split_file}: {len(paths)} obrazów -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--no-resume", action="store_true", help="nie wznawiaj nawet, jeśli jest last.pt")
    args = parser.parse_args()

    from ultralytics import YOLO

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_yaml = Path(cfg["yolo_data_dir"]) / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"brak {data_yaml} - najpierw uruchom prepare_yolo.py")

    if cfg.get("train_indices_file"):
        data_yaml = subset_data_yaml(Path(cfg["yolo_data_dir"]), Path(cfg["train_indices_file"]))

    run_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    write_versions(run_dir)

    last = run_dir / "weights" / "last.pt"
    if last.exists() and not args.no_resume:
        print("wznowienie od", last)
        try:
            YOLO(str(last)).train(resume=True)
        except AssertionError as e:  # Ultralytics: trening już zakończony, nie ma czego wznawiać
            print("Nie wznowiono:", e)
        return

    train_args = {k: cfg[k] for k in TRAIN_KEYS if k in cfg}
    train_args.update(cfg.get("augmentation", {}))
    print("nowy trening:", cfg["model"], train_args)
    YOLO(cfg["model"]).train(data=str(data_yaml), project=str(Path(cfg["output_dir"])), name=cfg["run_name"],
                             exist_ok=True, plots=True, **train_args)


if __name__ == "__main__":
    main()
