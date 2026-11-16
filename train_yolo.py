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
