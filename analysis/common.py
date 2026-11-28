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
RUNS = {
    "csrnet_crop_only": ("CSRNet", "crop_only", 42),
    "csrnet_crop_only_seed43": ("CSRNet", "crop_only", 43),
    "csrnet_crop_only_seed44": ("CSRNet", "crop_only", 44),
    "csrnet_geom_scale_cosine": ("CSRNet", "geom_scale_cosine", 42),
    "csrnet_geom_scale_cosine_seed43": ("CSRNet", "geom_scale_cosine", 43),
    "csrnet_geom_scale_cosine_seed44": ("CSRNet", "geom_scale_cosine", 44),
    "csrnet_geom_scale_cosine_ep120": ("CSRNet", "geom_scale_cosine_ep120", 42),
    "yolo26m_default": ("YOLO", "default", 42),
    "yolo26m_geom": ("YOLO", "geom", 42),
}
SPLITS = ("validation", "test")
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
