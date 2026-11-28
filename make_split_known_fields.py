"""Podział zbioru uczącego GWHD 2021 na „znane pola”: 80% do treningu i 20% jako test znanych pól.

Eksperyment „generalizacja na nowe domeny”: modele trenowane na 80% obrazów z domen uczących są oceniane
(a) na pozostałych 20% obrazów z TYCH SAMYCH domen (znane pola, in-domain) i
(b) na oficjalnym teście z nowymi domenami (nowe pola, out-of-domain).

Zasady:
- losowanie osobno w każdej domenie (każda domena ma ok. 20% obrazów w teście znanych pól), stałe ziarno;
- tylko zbiór uczący - walidacja i test oficjalne nie biorą udziału (domeny testowe nie trafiają do treningu);
- kontrola duplikatów: obrazy o identycznej zawartości (suma SHA-256 bajtów pliku) zawsze trafiają razem
  do tej samej części, żeby ten sam obraz nie był jednocześnie w treningu i w teście znanych pól.

Użycie:
    python make_split_known_fields.py                      # domyślnie: seed 42, 20%, splits/known_fields_seed42.json
    python make_split_known_fields.py --seed 43 --out splits/known_fields_seed43.json

Wynik (JSON): ``train`` i ``known_test`` - numery wierszy oficjalnego CSV zbioru uczącego (jak kolumna ``index``
w predykcjach), oraz liczby per domena i znalezione duplikaty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from src.dataset import ZIP_ROOT, load_split

ROOT = Path(__file__).resolve().parent


def image_hashes(zip_path: Path, names: list[str]) -> list[str]:
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        for i, n in enumerate(names):
            out.append(hashlib.sha256(zf.read(ZIP_ROOT + "images/" + n)).hexdigest())
            if (i + 1) % 500 == 0:
                print(f"  sumy kontrolne: {i + 1}/{len(names)}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-zip", default=str(ROOT / "data" / "raw" / "zenodo" / "gwhd_2021.zip"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--out", help="plik JSON (domyślnie splits/known_fields_seed<seed>.json)")
    args = parser.parse_args()

    zip_path = Path(args.data_zip)
    out = Path(args.out) if args.out else ROOT / "splits" / f"known_fields_seed{args.seed}.json"
    df = load_split(zip_path, "train")
    df["hash"] = image_hashes(zip_path, df["image_name"].tolist())

    # grupy duplikatów: identyczna zawartość = jedna jednostka losowania
    groups = df.groupby("hash").groups              # hash -> numery wierszy
    dups = [sorted(int(i) for i in idx) for idx in groups.values() if len(idx) > 1]
    cross_domain = [d for d in dups if df.loc[d, "domain"].nunique() > 1]
    if cross_domain:
        raise ValueError(f"duplikaty w różnych domenach (wymagają decyzji): {cross_domain}")

    rng = np.random.default_rng(args.seed)
    train, known_test, per_domain = [], [], {}
    for domain in sorted(df["domain"].unique()):
        units = sorted({tuple(sorted(int(i) for i in groups[h])) for h in df.loc[df.domain == domain, "hash"]})
        order = rng.permutation(len(units))
        n_images = sum(len(u) for u in units)
        target = round(args.test_frac * n_images)
        test_units, n_test = [], 0
        for k in order:                              # jednostki w losowej kolejności, aż do ok. 20% obrazów
            if n_test >= target:
                break
            test_units.append(units[k])
            n_test += len(units[k])
        test_set = {i for u in test_units for i in u}
        d_idx = [i for u in units for i in u]
        known_test += [i for i in d_idx if i in test_set]
        train += [i for i in d_idx if i not in test_set]
        per_domain[domain] = {"obrazy": n_images, "train": n_images - n_test, "known_test": n_test}

    train, known_test = sorted(train), sorted(known_test)
    assert not set(train) & set(known_test) and len(train) + len(known_test) == len(df)
    hashes_train = set(df.loc[train, "hash"])
    assert not hashes_train & set(df.loc[known_test, "hash"]), "ten sam obraz w obu częściach"

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "opis": "podział zbioru uczącego GWHD 2021 na trening (80%) i test znanych pól (20%), osobno w każdej domenie",
        "seed": args.seed, "test_frac": args.test_frac, "zrodlo": "competition_train.csv (numery wierszy)",
        "n_train": len(train), "n_known_test": len(known_test),
        "duplikaty_razem": dups, "per_domain": per_domain,
        "train": train, "known_test": known_test,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"train {len(train)} | test znanych pól {len(known_test)} | duplikaty (grupy): {len(dups)} -> {out}")
    for d, v in per_domain.items():
        print(f"  {d:16s} {v['obrazy']:4d} obrazów -> train {v['train']:4d}, test znanych pól {v['known_test']:3d}")


if __name__ == "__main__":
    main()
