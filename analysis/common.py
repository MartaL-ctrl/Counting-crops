"""Wspólne funkcje notebooków analiz: lista porównywanych modeli i wczytywanie predykcji.

Notebooki w ``analysis/`` czytają tylko pliki CSV z predykcjami (``outputs/<run>/eval_<split>/``)
i niczego nie trenują. Tabele zapisują do ``results/analysis/``, rysunki do ``figures/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results" / "analysis"
FIGURES = ROOT / "figures"
DATA_ZIP = ROOT / "data" / "raw" / "zenodo" / "gwhd_2021.zip"

# model -> (metoda, wariant, seed); kolejność = kolejność kolumn w tabelach
SPLITS = ("validation", "test")

# Wszystkie modele ocenione na teście (decyzje na walidacji, test raz na model). „Główne” modele porównania:
# CSRNet geom_scale_cosine_ep120 i YOLO default (YOLO26m), po 3 seedy. Pozostałe: warianty, generacje YOLO,
# kara za liczbę (countloss) i known80 (trening na 80% zbioru uczącego, eksperyment „znane vs nowe pola”).
ALL_RUNS = {
    "csrnet_crop_only": ("CSRNet", "crop_only", 42),
    "csrnet_crop_only_seed43": ("CSRNet", "crop_only", 43),
    "csrnet_crop_only_seed44": ("CSRNet", "crop_only", 44),
    "csrnet_geom_scale_cosine": ("CSRNet", "geom_scale_cosine", 42),
    "csrnet_geom_scale_cosine_seed43": ("CSRNet", "geom_scale_cosine", 43),
    "csrnet_geom_scale_cosine_seed44": ("CSRNet", "geom_scale_cosine", 44),
    "csrnet_geom_scale_cosine_ep120": ("CSRNet", "geom_scale_cosine_ep120", 42),
    "csrnet_geom_scale_cosine_ep120_seed43": ("CSRNet", "geom_scale_cosine_ep120", 43),
    "csrnet_geom_scale_cosine_ep120_seed44": ("CSRNet", "geom_scale_cosine_ep120", 44),
    "csrnet_geom_scale": ("CSRNet", "geom_scale", 42),
    "csrnet_cosine": ("CSRNet", "cosine", 42),
    "csrnet_geom_scale_cosine_ep120_countloss001": ("CSRNet", "ep120_countloss_0.01", 42),
    "csrnet_geom_scale_cosine_ep120_countloss01": ("CSRNet", "ep120_countloss_0.1", 42),
    "csrnet_geom_scale_cosine_ep120_countloss1": ("CSRNet", "ep120_countloss_1", 42),
    "csrnet_geom_scale_cosine_ep120_known80": ("CSRNet", "ep120_known80", 42),
    "yolo26m_default": ("YOLO", "default", 42),
    "yolo26m_default_seed43": ("YOLO", "default", 43),
    "yolo26m_default_seed44": ("YOLO", "default", 44),
    "yolo26m_geom": ("YOLO", "geom", 42),
    "yolo26m_geom_seed43": ("YOLO", "geom", 43),
    "yolo26m_geom_seed44": ("YOLO", "geom", 44),
    "yolov8m_default": ("YOLO", "yolov8m_default", 42),
    "yolov8m_geom": ("YOLO", "yolov8m_geom", 42),
    "yolo11m_default": ("YOLO", "yolo11m_default", 42),
    "yolo11m_geom": ("YOLO", "yolo11m_geom", 42),
    "yolo26m_default_known80": ("YOLO", "default_known80", 42),
}


def _has_both_splits(run: str) -> bool:
    return all((OUTPUTS / run / f"eval_{s}" / f"predictions_{s}.csv").exists() for s in SPLITS)


# do analiz trafiają tylko modele z predykcjami na walidacji i teście (brakujące są wypisywane)
RUNS = {r: v for r, v in ALL_RUNS.items() if _has_both_splits(r)}
MISSING_RUNS = [r for r in ALL_RUNS if r not in RUNS]
if MISSING_RUNS:
    print("analysis.common: pomijam modele bez predykcji walidacyjnych i testowych:", ", ".join(MISSING_RUNS))
KEY_COLS = ["index", "image_name", "domain", "true_count", "group"]


def predictions_path(run: str, split: str) -> Path:
    return OUTPUTS / run / f"eval_{split}" / f"predictions_{split}.csv"


def load_predictions(run: str, split: str) -> pd.DataFrame:
    """Predykcje jednego modelu (kolumny jak w evaluate.py / evaluate_yolo.py)."""
    return pd.read_csv(predictions_path(run, split))


def load_wide(split: str) -> pd.DataFrame:
    """Jedna tabela: kolumny wspólne + ``pred_<run>`` dla każdego modelu (wymaga spójnych plików)."""
    base = None
    for run in RUNS:
        p = load_predictions(run, split).sort_values("index").reset_index(drop=True)
        if base is None:
            base = p[KEY_COLS].copy()
        elif not all((p[c].to_numpy() == base[c].to_numpy()).all() for c in KEY_COLS):
            raise ValueError(f"{run} ({split}): inne obrazy / liczby referencyjne niż pozostałe modele")
        base[f"pred_{run}"] = p["pred_count"].to_numpy()
    return base
