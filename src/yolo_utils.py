"""Funkcje pomocnicze dla YOLO: konwersja adnotacji GWHD do formatu YOLO i liczenie kłosów
z detekcji (próg pewności wybierany na walidacji).

Bez zależności od biblioteki ``ultralytics`` - można je sprawdzić lokalnie bez GPU.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Część plików ``.png`` w wydaniu GWHD 2021 to w rzeczywistości JPEG (patrz docs/dane_gwhd.md).
# Przy rozpakowaniu dla YOLO zapisujemy je z rozszerzeniem zgodnym z zawartością.
PNG_MAGIC = b"\x89PNG"
JPEG_MAGIC = b"\xff\xd8\xff"


def image_suffix(data: bytes) -> str:
    """Rozszerzenie pliku zgodne z faktycznym formatem obrazu (``.png`` albo ``.jpg``)."""
    if data.startswith(PNG_MAGIC):
        return ".png"
    if data.startswith(JPEG_MAGIC):
        return ".jpg"
    raise ValueError("nieznany format obrazu (ani PNG, ani JPEG)")


def yolo_label_lines(points: np.ndarray, sizes: np.ndarray, image_size: int) -> list[str]:
    """Wiersze pliku etykiet YOLO: ``0 cx cy w h`` (klasa 0 = kłos, współrzędne znormalizowane 0-1).

    ``points`` - środki ramek przyciętych do obrazu ``(N, 2)``, ``sizes`` - ich szerokość
    i wysokość ``(N, 2)`` (kolumny ``points`` i ``sizes`` z ``load_split``), więc YOLO dostaje
    dokładnie te same kłosy, z których CSRNet buduje mapy gęstości.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    sizes = np.asarray(sizes, dtype=np.float64).reshape(-1, 2)
    if len(points) != len(sizes):
        raise ValueError(f"różna liczba punktów ({len(points)}) i rozmiarów ({len(sizes)})")
    norm = np.concatenate([points, sizes], axis=1) / image_size
    if len(norm) and (norm.min() < 0 or norm.max() > 1):
        raise ValueError("współrzędne ramek poza obrazem - czy ramki zostały przycięte?")
    return [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in norm]


def counts_at_threshold(confidences: Sequence[np.ndarray], threshold: float) -> np.ndarray:
    """Liczba detekcji z pewnością ``>= threshold`` dla każdego obrazu."""
    return np.array([int((np.asarray(c) >= threshold).sum()) for c in confidences])


def threshold_sweep(confidences: Sequence[np.ndarray], true_counts: Sequence[float],
                    thresholds: Sequence[float]) -> list[dict]:
    """MAE, RMSE i średni błąd liczby kłosów dla każdego progu pewności."""
    true = np.asarray(true_counts, dtype=np.float64)
    rows = []
    for t in thresholds:
        err = counts_at_threshold(confidences, t) - true
        rows.append({"threshold": float(t), "mae": float(np.abs(err).mean()),
                     "rmse": float(np.sqrt((err ** 2).mean())), "mean_error": float(err.mean())})
    return rows


def best_threshold(sweep: list[dict]) -> float:
    """Próg z najmniejszym MAE (przy remisie - mniejszy RMSE, potem niższy próg)."""
    return min(sweep, key=lambda r: (round(r["mae"], 9), round(r["rmse"], 9), r["threshold"]))["threshold"]
