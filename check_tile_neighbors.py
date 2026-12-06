"""Czy zdjęcia GWHD są sąsiednimi fragmentami jednego większego zdjęcia? (eksperyment B10: przeciek w teście znanych pól)

GWHD 2021 nie podaje, które zdjęcia 1024 × 1024 wycięto z tego samego większego zdjęcia (CSV: image_name, BoxesString,
domain; nazwy plików to skróty SHA-256). Sprawdzamy to z treści: jeśli dwa zdjęcia przylegały do siebie, prawa krawędź
jednego przechodzi płynnie w lewą krawędź drugiego (albo dolna w górną). Dla każdej pary zdjęć z tej samej domeny liczymy
korelację profili krawędzi (kolor wzdłuż krawędzi, uśredniony w blokach po 4 px). Punkt odniesienia: korelacja dwóch
sąsiednich kolumn pikseli wewnątrz jednego zdjęcia (tak wyglądałoby prawdziwe przyleganie).

Para jest „kandydatem na sąsiada”, jeśli korelacja > próg (domyślnie 0,8) i jest to wzajemnie najlepsze dopasowanie.
Wynik: liczba kandydatów w każdej domenie i ile z nich rozdziela podział known80 (jedno zdjęcie w treningu, drugie w teście
znanych pól). To tylko oszacowanie: przyleganie z odstępem albo nakładanie się wycinków nie zostanie wykryte.

Użycie: python check_tile_neighbors.py [--split-file splits/known_fields_seed42.json] [--threshold 0.8]
Wynik: results/analysis/b10_sasiednie_wycinki.csv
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

from src.dataset import ZIP_ROOT, load_split

ZIP = Path("data/raw/zenodo/gwhd_2021.zip")


def edge_profiles(img: np.ndarray) -> dict[str, np.ndarray]:
    a = img.astype(np.float32)
    def prof(v):  # (1024, 3) -> (256*3,), z-score
        v = v.reshape(256, 4, 3).mean(axis=1).ravel()
        return (v - v.mean()) / (v.std() + 1e-6)
    return {"L": prof(a[:, 0]), "R": prof(a[:, -1]), "T": prof(a[0]), "B": prof(a[-1]),
            "R_in": prof(a[:, -2])}  # druga kolumna od prawej: odniesienie dla sąsiednich pikseli


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", default="splits/known_fields_seed42.json")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--out", default="results/analysis/b10_sasiednie_wycinki.csv")
    args = p.parse_args()
    df = load_split(ZIP, "train")
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    known = set(split["known_test"])
    zf = zipfile.ZipFile(ZIP)
    prof = {}
    for k, (idx, r) in enumerate(df.iterrows()):
        prof[idx] = edge_profiles(np.asarray(Image.open(io.BytesIO(zf.read(ZIP_ROOT + "images/" + r.image_name))).convert("RGB")))
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(df)}", flush=True)
    n = 768
    ref = np.array([np.dot(v["R"], v["R_in"]) / n for v in prof.values()])
    print(f"odniesienie (sąsiednie kolumny w jednym zdjęciu): mediana korelacji {np.median(ref):.3f}, 5. percentyl {np.percentile(ref, 5):.3f}")
    rows, pairs = [], []
    for dom, g in df.groupby("domain"):
        ids = list(g.index)
        found = 0
        for a_side, b_side in [("R", "L"), ("B", "T")]:
            A = np.stack([prof[i][a_side] for i in ids]); B = np.stack([prof[i][b_side] for i in ids])
            C = A @ B.T / n
            np.fill_diagonal(C, -1)
            best_b, best_a = C.argmax(axis=1), C.argmax(axis=0)
            for i, j in enumerate(best_b):
                if C[i, j] > args.threshold and best_a[j] == i:
                    found += 1
                    ia, ib = ids[i], ids[j]
                    pairs.append({"domena": dom, "krawędź": a_side + "-" + b_side, "zdjęcie_a": ia, "zdjęcie_b": ib, "korelacja": C[i, j],
                                  "rozdziela_known80": (ia in known) != (ib in known)})
        sub = [q for q in pairs if q["domena"] == dom]
        rows.append({"domena": dom, "zdjęć": len(ids), "kandydaci na sąsiadów": found,
                     "rozdzielone przez known80": sum(q["rozdziela_known80"] for q in sub),
                     "zdjęcia known_test z sąsiadem w treningu": len({q["zdjęcie_a"] if q["zdjęcie_a"] in known else q["zdjęcie_b"]
                                                                      for q in sub if q["rozdziela_known80"]})})
    res = pd.DataFrame(rows)
    res.loc[len(res)] = {"domena": "RAZEM", "zdjęć": res["zdjęć"].sum(), "kandydaci na sąsiadów": res["kandydaci na sąsiadów"].sum(),
                         "rozdzielone przez known80": res["rozdzielone przez known80"].sum(),
                         "zdjęcia known_test z sąsiadem w treningu": res["zdjęcia known_test z sąsiadem w treningu"].sum()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    pd.DataFrame(pairs).to_csv(Path(args.out).with_name("b10_pary_kandydatow.csv"), index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    print(f"zdjęć known_test: {len(known)}; zapisano {args.out}")


if __name__ == "__main__":
    main()
