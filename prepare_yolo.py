"""Przygotowanie GWHD 2021 w formacie YOLO (Ultralytics) z archiwum ZIP z Zenodo.

Używa tych samych adnotacji co CSRNet (``load_split``: poprawki nazw, ramki przycięte do
obrazu), więc obie metody uczą się i są oceniane na tych samych kłosach i obrazach.

Użycie:
    python prepare_yolo.py --data-zip /content/data/gwhd_2021.zip --out /content/yolo_data
    python prepare_yolo.py --data-zip data/raw/zenodo/gwhd_2021.zip --out <katalog> --limit 20   # próba

Domyślnie tylko train i validation. Zbiór testowy (``--allow-test``) przygotowujemy dopiero
do jednorazowej końcowej oceny.

Wynik (``--out``):
    images/<nazwa>.png|.jpg   - obrazy (rozszerzenie zgodne z faktycznym formatem pliku)
    labels/<nazwa>.txt        - ramki ``0 cx cy w h`` (puste dla obrazów bez kłosów, no_box)
    <split>.txt               - lista ścieżek do obrazów podziału
    <split>_index.csv         - index (numer w CSV podziału, jak w CSRNet), image_name, yolo_file, domain, count
    data.yaml                 - opis zbioru dla Ultralytics (train / val / opcjonalnie test)
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path

import yaml

from src.dataset import IMAGE_SIZE, ZIP_ROOT, load_split
from src.yolo_utils import image_suffix, yolo_label_lines

YOLO_SPLITS = {"train": "train", "validation": "val", "test": "test"}  # nazwa w GWHD -> klucz w data.yaml


def prepare_split(zf: zipfile.ZipFile, zip_path: Path, split: str, out: Path, limit: int | None) -> int:
    df = load_split(zip_path, split)
    if limit is not None:
        df = df.iloc[:limit]
    img_dir, lbl_dir = out / "images", out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    index_rows, paths = [], []
    for idx, row in df.iterrows():
        data = zf.read(ZIP_ROOT + "images/" + row["image_name"])
        stem = Path(row["image_name"]).stem
        img_path = img_dir / (stem + image_suffix(data))
        if not img_path.exists() or img_path.stat().st_size != len(data):
            img_path.write_bytes(data)
        lines = yolo_label_lines(row["points"], row["sizes"], IMAGE_SIZE)
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        paths.append(str(img_path.resolve()))
        index_rows.append({"index": idx, "image_name": row["image_name"], "yolo_file": img_path.name,
                           "domain": row["domain"], "count": row["count"]})
        if (len(paths)) % 500 == 0:
            print(f"  {split}: {len(paths)}/{len(df)}", flush=True)

    (out / f"{split}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    with open(out / f"{split}_index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    n_boxes = int(df["count"].sum())
    print(f"{split}: {len(df)} obrazów, {n_boxes} ramek, {int((df['count'] == 0).sum())} bez kłosów")
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-zip", required=True, help="archiwum gwhd_2021.zip z Zenodo")
    parser.add_argument("--out", required=True, help="katalog wynikowy (np. /content/yolo_data)")
    parser.add_argument("--allow-test", action="store_true", help="przygotuj też zbiór testowy (tylko do końcowej oceny)")
    parser.add_argument("--limit", type=int, help="tylko pierwsze N obrazów każdego podziału (próba)")
    args = parser.parse_args()

    zip_path, out = Path(args.data_zip), Path(args.out)
    splits = ["train", "validation"] + (["test"] if args.allow_test else [])

    # Pliki etykiet są wspólne dla wszystkich podziałów (images/ + labels/) - nazwy muszą być unikalne.
    names = {s: set(load_split(zip_path, s)["image_name"]) for s in splits}
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            common = names[a] & names[b]
            if common:
                raise ValueError(f"te same nazwy obrazów w {a} i {b}: {sorted(common)[:5]}")

    with zipfile.ZipFile(zip_path) as zf:
        for split in splits:
            prepare_split(zf, zip_path, split, out, args.limit)

    data_yaml = {"path": str(out.resolve()), "names": {0: "wheat_head"}}
    data_yaml.update({YOLO_SPLITS[s]: f"{s}.txt" for s in splits})
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("Gotowe:", out / "data.yaml")


if __name__ == "__main__":
    main()
