"""Podział „znane pola” bez przecieku sąsiednich wycinków (B10): 80/20 w każdej domenie uczącej, ale PO GRUPACH.

Grupa = zbiór zdjęć połączonych krawędziami (para przylegających wycinków z ``check_tile_neighbors.py``,
``results/analysis/b10_pary_kandydatow.csv``), czyli odtworzone większe zdjęcie albo jego część. W każdej domenie grupy
są losowane (seed) i dodawane do testu znanych pól, dopóki nie obejmą ok. 20% zdjęć domeny; reszta to trening.
Dzięki temu żaden wykryty sąsiad zdjęcia testowego nie trafia do treningu. Nadal możliwe: przyleganie z odstępem
albo nakładanie się wycinków, którego metoda nie wykrywa.

Użycie: python make_split_known_fields_groups.py [--seed 42] [--frac 0.2]
Wynik:  splits/known_fields_groups_seed42.json (klucze train, known_test, jak splits/known_fields_seed42.json)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import load_split

ZIP = Path("data/raw/zenodo/gwhd_2021.zip")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--pairs", default="results/analysis/b10_pary_kandydatow.csv")
    args = p.parse_args()
    df = load_split(ZIP, "train")
    pairs = pd.read_csv(args.pairs)
    parent = {int(i): int(i) for i in df.index}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(pairs["zdjęcie_a"], pairs["zdjęcie_b"]):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    df = df.assign(grupa=[find(int(i)) for i in df.index])
    rng = np.random.default_rng(args.seed)
    train, known, rows = [], [], []
    for dom, g in df.groupby("domain"):
        sizes = g.groupby("grupa").size()
        order = rng.permutation(sizes.index.to_numpy())
        target, taken, chosen = args.frac * len(g), 0, []
        for grp in order:
            if taken >= target:
                break
            if taken + sizes[grp] > 1.5 * target and taken > 0:   # nie przekraczaj mocno 20%, jeśli już coś jest
                continue
            chosen.append(grp); taken += sizes[grp]
        kt = g.index[g.grupa.isin(chosen)].tolist()
        tr = g.index[~g.grupa.isin(chosen)].tolist()
        known += [int(i) for i in kt]; train += [int(i) for i in tr]
        rows.append({"domena": dom, "zdjęć": len(g), "grup": len(sizes), "największa grupa": int(sizes.max()),
                     "known_test": len(kt), "udział known_test %": round(100 * len(kt) / len(g), 1)})
    # kontrola: żaden wykryty sąsiad zdjęcia known_test nie jest w treningu
    ks = set(known)
    leak = sum(((a in ks) != (b in ks)) for a, b in zip(pairs["zdjęcie_a"], pairs["zdjęcie_b"]))
    out = Path(f"splits/known_fields_groups_seed{args.seed}.json")
    out.write_text(json.dumps({"train": sorted(train), "known_test": sorted(known), "seed": args.seed, "frac": args.frac,
                               "rule": "80/20 w domenie po grupach przylegających wycinków (check_tile_neighbors.py, korelacja > 0,8)"},
                              indent=1), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"train {len(train)}, known_test {len(known)} ({100 * len(known) / len(df):.1f}%); par sąsiadów rozdzielonych przez podział: {leak}")
    print("zapisano", out)


if __name__ == "__main__":
    main()
