"""Rysunki do pracy (PDF do LaTeX-a + PNG do podglądu) w ``outputs/figures/``.

Użycie:
    python make_figures.py data                      # rysunki o danych (rozdz. 3) - bez modelu
    python make_figures.py run --run outputs/<run>   # rysunki wyników jednego lub kilku treningów
    python make_figures.py run --run outputs/csrnet_crop_only --run outputs/csrnet_thesis_aug
    python make_figures.py summary                   # seria eksperymentów, 3 seedy, najgorsze przypadki
    python make_figures.py compare                   # CSRNet vs YOLO (wymaga ultralytics do ramek YOLO)

Tryb ``data`` czyta adnotacje (CSV z archiwum) i kilka obrazów; nie potrzebuje GPU ani checkpointu.
Tryb ``run`` czyta ``history.csv`` i wyniki ``evaluate.py`` (``eval_<split>/``) z katalogów treningów.
Rysunki z treningu testowego (smoke) służą tylko sprawdzeniu skryptu - nie wstawiamy ich do pracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from evaluate import count_group_edges  # noqa: E402
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, GWHDDensityDataset, load_split  # noqa: E402
from src.density import clip_boxes, density_map, downsample_density  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = ROOT / "data" / "raw" / "zenodo" / "gwhd_2021.zip"
OUT = ROOT / "outputs" / "figures"

SPLITS = ["train", "validation", "test"]
SPLIT_PL = {"train": "uczący", "validation": "walidacyjny", "test": "testowy"}
# stała kolejność kolorów kategorii (podzbiory, potem kolejne treningi)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
# walidacja fioletowa: pomarańczowy jest w pracy zarezerwowany dla "szkodzi / trudne domeny"
SPLIT_COLOR = {"train": "#2a78d6", "validation": "#8e5bd1", "test": "#1baf7a"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
POINT_COLOR = "#ff3b30"  # punkty/ramki na zdjęciach - kontrast z zielenią łanu
SIGMA, DOWNSAMPLE = 10.0, 8

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False,
})
WIDTH = 6.3  # [cal] szerokość kolumny tekstu A4 z marginesami 2,5 cm


def save(fig: plt.Figure, name: str) -> None:
    """Zapis PDF + PNG. Bez tytułów wewnątrz rysunku (opis jest w podpisie w pracy): usuwa tytuł całego rysunku
    i tytuł osi, gdy rysunek ma jeden panel; tytuły paneli przy kilku panelach zostają."""
    if fig._suptitle is not None:
        fig._suptitle.set_visible(False)
    main = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    if len(main) == 1:
        main[0].set_title("")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("zapisano", OUT / f"{name}.pdf")


def denormalize(image) -> np.ndarray:
    """Tensor (3, H, W) po normalizacji ImageNet -> tablica (H, W, 3) w [0, 1]."""
    img = image.numpy().transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return img.clip(0, 1)


def tys(n: int) -> str:
    """Liczba całkowita z separatorem tysięcy - spacją (polska notacja), np. 163 690."""
    return f"{n:,}".replace(",", "\u00a0")


def pl(x: float, digits: int = 1) -> str:
    """Liczba z przecinkiem dziesiętnym (polska notacja w pracy)."""
    return f"{x:.{digits}f}".replace(".", ",")


def image_axes(ax) -> None:
    """Zdjęcie/mapa bez osi, siatki i ramki."""
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def overlay(ax, density: np.ndarray, extent: tuple, vmax: float | None = None) -> None:
    """Mapa gęstości na zdjęciu; piksele bliskie zeru przezroczyste (nie barwią całego zdjęcia)."""
    masked = np.ma.masked_less(density, density.max() * 0.05 if density.max() > 0 else 1)
    ax.imshow(masked, cmap="Reds", alpha=0.65, extent=extent, vmin=0, vmax=vmax, interpolation="nearest")


# --------------------------------------------------------------------------- dane (rozdz. 3)

def fig_count_hist(dfs: dict[str, pd.DataFrame], edges: list[float]) -> None:
    """Rozkład liczby kłosów na obraz w podzbiorach + progi grup (tercyle zbioru uczącego)."""
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.6), sharex=True)
    bins = np.arange(0, max(df["count"].max() for df in dfs.values()) + 6, 5)
    for ax, split in zip(axes, SPLITS):
        c = dfs[split]["count"]
        ax.hist(c, bins=bins, color=SPLIT_COLOR[split], edgecolor="white", linewidth=0.8)
        for e in edges:
            ax.axvline(e + 0.5, color=INK, linestyle="--", linewidth=1)
        ax.set_ylabel("obrazy")
        ax.set_title(f"zbiór {SPLIT_PL[split]} ({tys(len(c))} obrazów, mediana {np.median(c):g}, "
                     f"średnio {pl(c.mean())})", loc="left")
    top = axes[0].get_ylim()[1]
    for i, e in enumerate(edges):  # pierwszy podpis na lewo od linii, kolejne na prawo - bez nakładania
        left = i == 0 and len(edges) > 1
        axes[0].text(e + 0.5 + (-3 if left else 3), top * 0.9, f"próg {e:g}", fontsize=8, color=INK,
                     ha="right" if left else "left", va="center")
    axes[-1].set_xlabel("liczba kłosów na obrazie")
    fig.tight_layout()
    save(fig, "dane_rozklad_liczby_klosow")


def nice_group_labels(edges: list[float]) -> list[str]:
    """Etykiety grup do rysunków: liczby kłosów są całkowite, więc (34, 54] = 35–54."""
    return [f"≤ {edges[0]:g}", f"{edges[0] + 1:g}–{edges[1]:g}", f"> {edges[1]:g}"]


def fig_count_groups(dfs: dict[str, pd.DataFrame], edges: list[float]) -> pd.DataFrame:
    """Udział grup liczby kłosów w podzbiorach (słupki skumulowane do 100%) + tabela CSV."""
    labels = nice_group_labels(edges)
    rows = []
    for split in SPLITS:
        g = np.searchsorted(edges, dfs[split]["count"].to_numpy(), side="left")
        for k, lab in enumerate(labels):
            rows.append({"podzbior": SPLIT_PL[split], "grupa": lab, "obrazy": int((g == k).sum()),
                         "procent": 100 * float((g == k).mean())})
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "dane_grupy_liczby_klosow.csv", index=False)

    fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
    shades = ["#9ec5f4", "#3987e5", "#1c5cab"]  # jedna barwa, jaśniej = mniej kłosów
    for i, split in enumerate(SPLITS):
        left = 0.0
        for k, lab in enumerate(labels):
            p = table[(table.podzbior == SPLIT_PL[split]) & (table.grupa == lab)]["procent"].item()
            ax.barh(i, p, left=left, color=shades[k], edgecolor="white", linewidth=2,
                    label=lab if i == 0 else None)
            if p >= 6:
                ax.text(left + p / 2, i, f"{p:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if k else INK)
            left += p
    ax.set_yticks(range(3), [SPLIT_PL[s] for s in SPLITS])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("udział obrazów [%]")
    ax.grid(axis="y", visible=False)
    ax.legend(title="liczba kłosów", ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    save(fig, "dane_grupy_liczby_klosow")
    return table


def fig_domains(dfs: dict[str, pd.DataFrame]) -> None:
    """Liczba obrazów w każdej domenie, kolor = podzbiór."""
    rows = []
    for split in SPLITS:
        vc = dfs[split]["domain"].value_counts()
        rows += [(split, d, n) for d, n in vc.items()]
    fig, ax = plt.subplots(figsize=(WIDTH, 7.6))
    y = 0
    for split in SPLITS:
        part = [r for r in rows if r[0] == split]
        for _, d, n in part:
            ax.barh(y, n, color=SPLIT_COLOR[split], height=0.75)
            ax.text(n + 4, y, str(n), va="center", fontsize=7, color=MUTED)
            y += 1
        y += 0.8
    names = [d for split in SPLITS for (s, d, _) in rows if s == split]
    pos = []
    y = 0
    for split in SPLITS:
        k = sum(1 for r in rows if r[0] == split)
        pos += list(np.arange(y, y + k))
        y += k + 0.8
    ax.set_yticks(pos, names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("liczba obrazów")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=SPLIT_COLOR[s]) for s in SPLITS],
              labels=[f"{SPLIT_PL[s]} ({dfs[s]['domain'].nunique()} domen)" for s in SPLITS], loc="lower right")
    save(fig, "dane_domeny")


def fig_box_sizes(dfs: dict[str, pd.DataFrame]) -> None:
    """Rozkład rozmiaru kłosa: pierwiastek z pola ramki (po przycięciu), osobno dla podzbiorów."""
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.2), sharex=True)
    bins = np.arange(0, 250, 5)
    for ax, split in zip(axes, SPLITS):
        b = np.concatenate([clip_boxes(x, 1024, 1024) for x in dfs[split]["boxes"]])
        size = np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
        ax.hist(size, bins=bins, color=SPLIT_COLOR[split], edgecolor="white", linewidth=0.8)
        ax.axvline(np.median(size), color=INK, linestyle="--", linewidth=1)
        poza = 100 * (size >= 250).mean()
        dop = f"; {pl(poza)}% ≥ 250 px poza wykresem" if round(poza, 1) > 0 else ""
        ax.set_title(f"zbiór {SPLIT_PL[split]}: mediana {np.median(size):.0f} px ({tys(len(size))} ramek{dop})",
                     loc="left")
        ax.set_ylabel("ramki")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: tys(int(v))))
    axes[-1].set_xlabel("rozmiar kłosa = √(szerokość × wysokość ramki) [px]")
    fig.tight_layout()
    save(fig, "dane_rozmiar_klosow")


def fig_density_example(zip_path: Path, dfs: dict[str, pd.DataFrame]) -> None:
    """Etapy przygotowania etykiety: ramki -> punkty -> mapa gęstości -> mapa zmniejszona 8x."""
    df = dfs["train"]
    idx = int((df["count"] - df["count"].median()).abs().idxmin())  # obraz o typowej liczbie kłosów
    ds = GWHDDensityDataset(zip_path, "train", sigma=SIGMA, indices=[idx])
    img = ds.read_image(0)
    boxes = clip_boxes(df.loc[idx, "boxes"], 1024, 1024)
    pts = df.loc[idx, "points"]
    dens = density_map(pts, 1024, 1024, SIGMA)
    small = downsample_density(dens, DOWNSAMPLE)

    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.9))
    axes[0].imshow(img)
    for x1, y1, x2, y2 in boxes:
        axes[0].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=POINT_COLOR, linewidth=0.6))
    axes[0].set_title(f"(a) ramki ({len(boxes)})")
    axes[1].imshow(img)
    axes[1].scatter(pts[:, 0], pts[:, 1], s=4, color=POINT_COLOR, linewidths=0)
    axes[1].set_title("(b) środki ramek")
    axes[2].imshow(dens, cmap="Blues")
    axes[2].set_title(f"(c) mapa 1024×1024\nsuma = {pl(dens.sum(), 2)}")
    axes[3].imshow(small, cmap="Blues", interpolation="nearest")
    axes[3].set_title(f"(d) mapa 128×128\nsuma = {pl(small.sum(), 2)}")
    for ax in axes:
        image_axes(ax)
    fig.tight_layout()
    save(fig, "dane_przyklad_mapy_gestosci")
    print(f"  obraz: {df.loc[idx, 'image_name']} ({df.loc[idx, 'domain']}), {len(pts)} kłosów, sigma={SIGMA}")


def fig_augmentation(zip_path: Path, dfs: dict[str, pd.DataFrame]) -> None:
    """Ten sam wycinek (to samo ziarno losowania) bez augmentacji i z profilami thesis_aug oraz geom_scale, z mapami.

    thesis_aug: odbicie, jasność, kontrast. geom_scale: losowa skala s ~ U[0,6; 1,4] (obszar 256/s px przeskalowany
    do 256 px), odbicie i obrót o 90°. Przy geom_scale położenie wycinka zależy od wylosowanej skali, więc kadr
    może się różnić od pozostałych wierszy.
    """
    df = dfs["train"]
    idx = [int(i) for i in df.index[(df["count"] >= 40) & (df["count"] <= 60)][:3]]
    names = ["crop_only", "thesis_aug", "geom_scale"]
    labels = {"crop_only": "bez augmentacji\n(crop_only)", "thesis_aug": "odbicie, jasność,\nkontrast (thesis_aug)",
              "geom_scale": "skala, odbicie,\nobrót (geom_scale)"}
    ds = {n: GWHDDensityDataset(zip_path, "train", sigma=SIGMA, crop_size=256, indices=idx, augmentation=n) for n in names}
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 6.6))
    for k in range(3):
        # dla przejrzystości rysunku wybieramy ziarno, przy którym thesis_aug odbija wycinek
        for seed in range(1000 + 50 * k, 1050 + 50 * k):
            samples = {}
            for n in names:
                np.random.seed(seed)
                samples[n] = ds[n][k]
            a, b = samples["crop_only"], samples["thesis_aug"]
            if a["count"] > 0 and not np.array_equal(a["density"].numpy(), b["density"].numpy()):
                break
        for row, n in enumerate(names):
            s = samples[n]
            ax = axes[row, k]
            ax.imshow(denormalize(s["image"]))
            overlay(ax, s["density"][0].numpy(), extent=(0, 256, 256, 0))
            cnt = int(s["count"])
            word = "kłos" if cnt == 1 else ("kłosy" if cnt % 10 in (2, 3, 4) and cnt % 100 not in (12, 13, 14) else "kłosów")
            ax.set_title(f"{cnt} {word}, suma mapy {pl(s['density'].sum(), 2)}", fontsize=7.5)
            image_axes(ax)
            if k == 0:
                ax.set_ylabel(labels[n], fontsize=8)
    fig.tight_layout()
    save(fig, "dane_augmentacja")


def run_data(zip_path: Path) -> None:
    dfs = {s: load_split(zip_path, s) for s in SPLITS}
    edges = count_group_edges(zip_path, 3)
    fig_count_hist(dfs, edges)
    print(fig_count_groups(dfs, edges).to_string(index=False))
    fig_domains(dfs)
    fig_box_sizes(dfs)
    fig_density_example(zip_path, dfs)
    fig_augmentation(zip_path, dfs)


# --------------------------------------------------------------------------- wyniki (rozdz. 5)

def load_run(run_dir: Path, split: str) -> dict:
    cfg_path = run_dir / "config.yaml"
    name = run_dir.name
    if cfg_path.exists():
        import yaml
        name = yaml.safe_load(cfg_path.read_text(encoding="utf-8")).get("run_name", name)
    ev = run_dir / f"eval_{split}"
    return {
        "name": name,
        "history": pd.read_csv(run_dir / "history.csv"),
        "pred": pd.read_csv(ev / f"predictions_{split}.csv") if ev.exists() else None,
        "metrics": pd.read_csv(ev / f"metrics_{split}.csv") if ev.exists() else None,
        "groups": json.loads((ev / "count_groups.json").read_text(encoding="utf-8")) if ev.exists() else None,
    }


def fig_learning_curves(runs: list[dict], tag: str) -> None:
    """Strata treningowa i val MAE w funkcji epoki (dwa osobne wykresy, nie dwie osie y)."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    for r, color in zip(runs, SERIES):
        color = RUN_COLOR.get(r["name"].removeprefix("csrnet_"), color)
        h = r["history"]
        axes[0].plot(h["epoch"], h["train_loss"], color=color, linewidth=1.5, label=run_disp(r["name"]))
        ev = h.dropna(subset=["val_mae"])
        best = ev.loc[ev["val_mae"].idxmin()]
        label = f"{run_disp(r['name'])} (min. {pl(best['val_mae'], 2)}, epoka {int(best['epoch'])})"
        axes[1].plot(ev["epoch"], ev["val_mae"], "o-", color=color, linewidth=1.5, markersize=4, label=label)
        # najlepsza epoka (wybrany checkpoint) - pusty pierścień wokół punktu
        axes[1].plot(best["epoch"], best["val_mae"], "o", markersize=10, markerfacecolor="none",
                     markeredgecolor=color, markeredgewidth=1.5)
    axes[0].set(title="strata treningowa (MSE)", xlabel="epoka", yscale="log")
    # zwykłe liczby zamiast zapisu 9×10⁻¹ (zakres straty mieści się w jednej dekadzie)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: pl(v, 2)))
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: pl(v, 1)))
    axes[1].set(title="MAE na zbiorze walidacyjnym", xlabel="epoka", ylabel="MAE [kłosy]")
    fig.tight_layout()
    if len(runs) > 1:  # wspólna legenda pod wykresami - w polu wykresu zasłaniała punkty
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=7, ncol=len(runs), loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, f"wyniki_krzywe_uczenia{tag}")


# nazwy wariantów CSRNet do podpisów (bez prefiksu kodowego) i stałe kolory jak w analysis/common.py
RUN_COLOR = {"crop_only": "#8e5bd1", "geom_scale_cosine": "#2a78d6", "cosine": "#9a9890"}


def run_disp(name: str) -> str:
    n = name.removeprefix("csrnet_")
    return n.replace("geom_scale_cosine", "geom_scale + cosine") if n != name else name


def fig_scatter(runs: list[dict], split: str, tag: str, colors: list[str] | None = None) -> None:
    """Przewidziana vs referencyjna liczba kłosów per obraz (po jednym panelu na trening)."""
    runs = [r for r in runs if r["pred"] is not None]
    if not runs:
        return
    if colors is None:
        colors = [RUN_COLOR.get(r["name"].removeprefix("csrnet_"), c) for r, c in zip(runs, SERIES)]
    fig, axes = plt.subplots(1, len(runs), figsize=(min(WIDTH, 3.1 * len(runs)), 3.1), squeeze=False)
    lim = max(max(r["pred"]["true_count"].max(), r["pred"]["pred_count"].max()) for r in runs) * 1.05
    for k, (ax, r, color) in enumerate(zip(axes[0], runs, colors)):
        p = r["pred"]
        m = r["metrics"].query("scope == 'all'").iloc[0]
        ax.plot([0, lim], [0, lim], color=MUTED, linestyle="--", linewidth=1)
        ax.scatter(p["true_count"], p["pred_count"], s=9, color=color, alpha=0.6, linewidths=0)
        for e in r["groups"]["edges"]:
            ax.axvline(e + 0.5, color=GRID, linewidth=1, zorder=0)
        ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal", xlabel="referencyjna liczba kłosów",
               ylabel="przewidziana liczba kłosów" if k == 0 else None)
        # krótki tytuł - przy kilku panelach dłuższe nachodziły na siebie; podzbiór i n w nadtytule
        ax.set_title(f"{run_disp(r['name'])}\nMAE {pl(m['mae'], 2)}, RMSE {pl(m['rmse'], 2)}", fontsize=8)
    fig.tight_layout()
    save(fig, f"wyniki_rozrzut_{split}{tag}")


def fig_group_mae(runs: list[dict], split: str, tag: str) -> None:
    """MAE w grupach liczby kłosów; słupki obok siebie dla kolejnych treningów (np. CSRNet vs YOLO)."""
    runs = [r for r in runs if r["metrics"] is not None]
    if not runs:
        return
    labels = runs[0]["groups"]["labels"]
    x = np.arange(len(labels))
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    for j, (r, color) in enumerate(zip(runs, SERIES)):
        g = r["metrics"].query("scope == 'group'").set_index("name").reindex(labels)
        bars = ax.bar(x + (j - (len(runs) - 1) / 2) * width, g["mae"], width * 0.92, color=color, label=r["name"])
        for b, n in zip(bars, g["n_images"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"n={n:.0f}", ha="center", va="bottom",
                    fontsize=7, color=MUTED)
    edges = runs[0]["groups"]["edges"]
    ax.set_xticks(x, [f"{lab} kłosów" for lab in nice_group_labels(edges)] if len(edges) == 2 else labels)
    ax.set_ylabel(f"MAE [kłosy], zbiór {SPLIT_PL[split]}")
    ax.grid(axis="x", visible=False)
    if len(runs) > 1:
        ax.legend(fontsize=7)
    save(fig, f"wyniki_mae_grupy_{split}{tag}")


def run_runs(run_dirs: list[Path], split: str, tag: str) -> None:
    runs = [load_run(d, split) for d in run_dirs]
    fig_learning_curves(runs, tag)
    fig_scatter(runs, split, tag)
    fig_group_mae(runs, split, tag)


# --------------------------------------------------------------------------- zestawienia serii (rozdz. 5)

OUTPUTS = ROOT / "outputs"
# seria "jedna zmiana naraz" (seed 42): katalog -> podpis na rysunku
ABLATION = {
    "csrnet_crop_only": "crop_only (odniesienie)",
    "csrnet_thesis_aug": "thesis_aug: odbicie + jasność/kontrast",
    "csrnet_cosine": "cosine: lr cosinusowy",
    "csrnet_box_kernel": "box_kernel: jądro z ramek",
    "csrnet_crop384": "crop384: wycinek 384",
    "csrnet_geom_scale": "geom_scale: skala + odbicie + obrót",
    "csrnet_geom_scale_cosine": "geom_scale + cosine",
}
SEED_RUNS = {
    "crop_only": ["csrnet_crop_only", "csrnet_crop_only_seed43", "csrnet_crop_only_seed44"],
    "geom_scale + cosine": ["csrnet_geom_scale_cosine", "csrnet_geom_scale_cosine_seed43",
                            "csrnet_geom_scale_cosine_seed44"],
}


def last_evals(history: pd.DataFrame, n: int = 5) -> pd.Series:
    return history.dropna(subset=["val_mae"])["val_mae"].tail(n)


def fig_ablation(split: str = "validation") -> None:
    """Seria jedna-zmiana-naraz: (a) MAE łącznie - najlepszy checkpoint i średnia z 5 ostatnich ocen,
    (b) MAE w grupie obrazów z największą liczbą kłosów."""
    runs = {d: load_run(OUTPUTS / d, split) for d in ABLATION}
    names = list(ABLATION.values())
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    for i, (d, r) in enumerate(runs.items()):
        best = r["metrics"].query("scope == 'all'").iloc[0]["mae"]
        last = last_evals(r["history"])
        axes[0].errorbar(last.mean(), i + 0.15, xerr=last.std(), fmt="o", color=SERIES[0], markersize=5,
                         capsize=3, linewidth=1.2, label="średnia ± odch. z 5 ostatnich ocen" if i == 0 else None)
        axes[0].plot(best, i - 0.15, "D", color=INK, markersize=4.5, label="najlepszy checkpoint" if i == 0 else None)
        labels = r["groups"]["labels"]
        g = r["metrics"].query("scope == 'group'").set_index("name").loc[labels[-1]]
        axes[1].barh(i, g["mae"], height=0.6, color=SERIES[1])
        axes[1].text(g["mae"] + 0.6, i, pl(g["mae"]), va="center", fontsize=7, color=MUTED)
    ref = runs["csrnet_crop_only"]["metrics"].query("scope == 'all'").iloc[0]["mae"]
    axes[0].axvline(ref, color=GRID, linewidth=1.2, zorder=0)
    axes[0].set_yticks(y, names, fontsize=7.5)
    axes[0].invert_yaxis()
    n_all = int(runs["csrnet_crop_only"]["metrics"].query("scope == 'all'").iloc[0]["n_images"])
    axes[0].set(xlabel="MAE [kłosy]", title=f"(a) wszystkie obrazy (n = {n_all})")
    n_dense = int(runs["csrnet_crop_only"]["metrics"].query("scope == 'group'").iloc[-1]["n_images"])
    edges = runs["csrnet_crop_only"]["groups"]["edges"]
    axes[1].set(xlabel="MAE [kłosy]", title=f"(b) > {edges[-1]:g} kłosów (n = {n_dense})")
    axes[1].set_xlim(0, axes[1].get_xlim()[1] * 1.08)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"seria „jedna zmiana naraz” (seed 42), zbiór {SPLIT_PL[split]}", fontsize=9)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, "wyniki_ablacja")


def seed_table(split: str = "validation") -> pd.DataFrame:
    """MAE per (wariant, seed, zakres, nazwa) z plików evaluate.py."""
    rows = []
    for variant, dirs in SEED_RUNS.items():
        for d in dirs:
            m = load_run(OUTPUTS / d, split)["metrics"]
            for rec in m.itertuples():
                rows.append({"variant": variant, "run": d, "scope": rec.scope, "name": rec.name,
                             "n": rec.n_images, "mae": rec.mae, "rmse": rec.rmse, "mean_true": rec.mean_true_count})
    return pd.DataFrame(rows)


def fig_seed_groups(split: str = "validation") -> None:
    """Średnia ± odchylenie z 3 seedów: MAE łącznie i w grupach liczby kłosów (osobne skale osi)."""
    t = seed_table(split)
    groups = load_run(OUTPUTS / SEED_RUNS["crop_only"][0], split)["groups"]
    panels = [("all", "all", "wszystkie obrazy")] + [
        ("group", lab, f"{nice} kłosów") for lab, nice in zip(groups["labels"], nice_group_labels(groups["edges"]))]
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 2.3))
    for ax, (scope, name, title) in zip(axes, panels):
        part = t[(t.scope == scope) & (t.name == name)]
        for j, (variant, color) in enumerate(zip(SEED_RUNS, SERIES)):
            v = part[part.variant == variant]["mae"]
            ax.bar(j, v.mean(), yerr=v.std(), width=0.65, color=color, capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": INK})
            ax.scatter(np.full(len(v), j), v, s=10, color=INK, zorder=3, linewidths=0)
            ax.text(j + 0.36, v.mean(), pl(v.mean(), 2), ha="left", va="center", fontsize=7)
        n = int(part["n"].iloc[0])
        ax.set_title(f"{title}\n(n = {n})", fontsize=8)
        ax.set_xticks([])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE [kłosy]")
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=c) for c in SERIES[:len(SEED_RUNS)]],
               labels=[f"{v} (3 seedy)" for v in SEED_RUNS], ncol=2, fontsize=7,
               loc="upper center", bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(f"średnia ± odchylenie z 3 treningów (seed 42, 43, 44; kropki = pojedyncze treningi), "
                 f"zbiór {SPLIT_PL[split]}", fontsize=8.5)
    fig.tight_layout()
    save(fig, "wyniki_seedy_grupy")


def fig_seed_domains(split: str = "validation") -> None:
    """MAE w domenach: średnia ± odchylenie z 3 seedów dla obu wariantów (oś logarytmiczna)."""
    t = seed_table(split)
    dom = t[t.scope == "domain"]
    order = (dom.groupby("name")["mean_true"].first().sort_values()).index.tolist()
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    for j, (variant, color) in enumerate(zip(SEED_RUNS, SERIES)):
        s = dom[dom.variant == variant].groupby("name")["mae"].agg(["mean", "std"]).reindex(order)
        yy = np.arange(len(order)) + (j - 0.5) * 0.3
        ax.errorbar(s["mean"], yy, xerr=s["std"], fmt="o", color=color, markersize=5, capsize=2.5,
                    linewidth=1.1, label=variant)
    info = dom.groupby("name")[["n", "mean_true"]].first().reindex(order)
    ax.set_yticks(range(len(order)), [f"{d} (n={int(r.n)}, śr. {pl(r.mean_true, 0)} kłosów)"
                                      for d, r in info.iterrows()], fontsize=7.5)
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20, 50]
    ax.set_xticks(ticks, [pl(v, 1) if v < 1 else f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("MAE [kłosy] (skala logarytmiczna)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7.5, loc="lower right", title="średnia ± odch. z 3 seedów", title_fontsize=7.5)
    ax.set_title(f"zbiór {SPLIT_PL[split]}: domeny od najmniejszej średniej liczby kłosów na obraz",
                 loc="left")
    fig.tight_layout()
    save(fig, "wyniki_seedy_domeny")


def pick_worst(pred: pd.DataFrame, n_under: int, n_over: int) -> list:
    """``n_under`` obrazów z największym zaniżeniem i ``n_over`` z największym zawyżeniem
    (najwyżej dwa z jednej domeny)."""
    picks = []
    for sign, n in ((-1, n_under), (1, n_over)):
        chosen = []
        for rec in pred.loc[(pred["error"] * sign).sort_values(ascending=False).index].itertuples():
            if len(chosen) == n:
                break
            if rec.error * sign > 0 and sum(1 for q in picks + chosen if q.domain == rec.domain) < 2:
                chosen.append(rec)
        picks += chosen
    return picks


def load_csrnet(run: str):
    import torch

    from src.model import CSRNet
    from src.utils import load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(OUTPUTS / run / "best.pt", map_location=device)
    model = CSRNet(pretrained=False).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, ckpt["config"], device


def csrnet_map(model, cfg: dict, device, zip_path: Path, split: str, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Zdjęcie (H, W, 3) i przewidziana mapa gęstości (H/8, W/8) w jednostkach kłosów."""
    import torch

    ds = GWHDDensityDataset(zip_path, split, sigma=cfg["sigma"], indices=[index], kernel=cfg.get("kernel", "fixed"))
    with torch.no_grad():
        pred = model(ds[0]["image"].unsqueeze(0).to(device))[0, 0].cpu().numpy() / float(cfg["density_scale"])
    return ds.read_image(0), pred


def draw_boxes(ax, img: np.ndarray, boxes: np.ndarray, color: str = POINT_COLOR) -> None:
    ax.imshow(img)
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=0.4))


def fig_worst_cases(run: str, zip_path: Path, n_under: int = 3, n_over: int = 1, split: str = "validation") -> None:
    """Najgorsze predykcje wybranego modelu: zdjęcie z ramkami (liczba prawdziwa) i przewidziana mapa.

    Wybór: ``n_under`` obrazów z największym zaniżeniem i ``n_over`` z największym zawyżeniem,
    najwyżej dwa z jednej domeny. Uruchamia model (GPU, jeśli jest) tylko na tych obrazach.
    """
    r = load_run(OUTPUTS / run, split)
    picks = pick_worst(r["pred"], n_under, n_over)
    model, cfg, device = load_csrnet(run)
    df = load_split(zip_path, split)

    fig, axes = plt.subplots(2, len(picks), figsize=(WIDTH, 4.3))
    for k, rec in enumerate(picks):
        img, pred = csrnet_map(model, cfg, device, zip_path, split, int(rec.index))
        draw_boxes(axes[0, k], img, clip_boxes(df.loc[int(rec.index), "boxes"], 1024, 1024))
        axes[0, k].set_title(f"{rec.domain}\nprawdziwa liczba: {rec.true_count:.0f}", fontsize=7.5)
        axes[1, k].imshow(img)
        overlay(axes[1, k], np.clip(pred, 0, None), extent=(0, 1024, 1024, 0))
        axes[1, k].set_title(f"przewidziana: {pl(pred.sum())}\nbłąd {'+' if rec.error > 0 else '−'}"
                             f"{pl(abs(rec.error))}", fontsize=7.5)
        for ax in axes[:, k]:
            image_axes(ax)
        print(f"  {rec.domain} {rec.image_name}: {rec.true_count:.0f} -> {pred.sum():.1f} (CSV: {rec.pred_count:.1f})")
    fig.suptitle(f"najgorsze predykcje: {r['name']}, zbiór {SPLIT_PL[split]} "
                 "(góra: ramki z adnotacji, dół: przewidziana mapa gęstości)", fontsize=8)
    fig.tight_layout(h_pad=1.2)
    save(fig, "wyniki_najgorsze_przypadki")


# --------------------------------------------------------------------------- CSRNet vs YOLO (rozdz. 5)

CSRNET_BEST = "geom_scale + cosine"  # klucz w SEED_RUNS: wybrany wariant CSRNet (3 seedy)
YOLO_RUNS = {"yolo26m_default": "YOLO26m, augm. domyślne", "yolo26m_geom": "YOLO26m, augm. jak CSRNet"}
METHOD_COLOR = {"CSRNet": SERIES[1], "yolo26m_default": SERIES[2], "yolo26m_geom": SERIES[3]}


def load_eval(run: str, split: str) -> dict:
    """Wyniki evaluate.py / evaluate_yolo.py (te same pliki dla obu metod)."""
    ev = OUTPUTS / run / f"eval_{split}"
    return {"name": run, "pred": pd.read_csv(ev / f"predictions_{split}.csv"),
            "metrics": pd.read_csv(ev / f"metrics_{split}.csv"),
            "groups": json.loads((ev / "count_groups.json").read_text(encoding="utf-8"))}


def method_values(split: str, scope: str, name: str) -> list[tuple[str, str, np.ndarray]]:
    """(klucz koloru, podpis, wartości MAE) dla CSRNet (3 seedy) i każdego YOLO (1 trening)."""
    out = []
    csr = [load_eval(d, split)["metrics"].set_index(["scope", "name"]).loc[(scope, name), "mae"]
           for d in SEED_RUNS[CSRNET_BEST]]
    out.append(("CSRNet", f"CSRNet {CSRNET_BEST} (3 seedy)", np.array(csr)))
    for run, label in YOLO_RUNS.items():
        m = load_eval(run, split)["metrics"].set_index(["scope", "name"])
        out.append((run, f"{label} (1 trening)", np.array([m.loc[(scope, name), "mae"]])))
    return out


def fig_compare_groups(split: str = "validation") -> None:
    groups = load_eval(SEED_RUNS[CSRNET_BEST][0], split)["groups"]
    n = load_eval(SEED_RUNS[CSRNET_BEST][0], split)["metrics"].set_index(["scope", "name"])["n_images"]
    panels = [("all", "all", "wszystkie obrazy")] + [
        ("group", lab, f"{nice} kłosów") for lab, nice in zip(groups["labels"], nice_group_labels(groups["edges"]))]
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 2.4))
    for ax, (scope, name, title) in zip(axes, panels):
        vals = method_values(split, scope, name)
        for j, (key, _, v) in enumerate(vals):
            ax.bar(j, v.mean(), width=0.7, color=METHOD_COLOR[key],
                   yerr=v.std(ddof=1) if len(v) > 1 else None, capsize=3, error_kw={"elinewidth": 1, "ecolor": INK})
            if len(v) > 1:
                ax.scatter(np.full(len(v), j), v, s=9, color=INK, zorder=3, linewidths=0)
            ax.text(j, v.mean() * 0.5, pl(v.mean(), 2), ha="center", va="center", fontsize=6.5, color="white",
                    rotation=90)
        ax.set_title(f"{title}\n(n = {int(n[(scope, name)])})", fontsize=8)
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE [kłosy]")
    labels = [lab for _, lab, _ in method_values(split, "all", "all")]
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=METHOD_COLOR[k]) for k in ["CSRNet", *YOLO_RUNS]],
               labels=labels, ncol=3, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(f"CSRNet vs YOLO, zbiór {SPLIT_PL[split]} (CSRNet: średnia ± odch., kropki = seedy)", fontsize=8.5)
    fig.tight_layout()
    save(fig, f"porownanie_grupy_{split}")


def fig_compare_domains(split: str = "validation") -> None:
    m0 = load_eval(SEED_RUNS[CSRNET_BEST][0], split)["metrics"]
    dom = m0[m0.scope == "domain"].sort_values("mean_true_count")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.8))
    offsets = [-0.25, 0.0, 0.25]
    for i, d in enumerate(dom["name"]):
        for off, (key, label, v) in zip(offsets, method_values(split, "domain", d)):
            ax.errorbar(v.mean(), i + off, xerr=v.std(ddof=1) if len(v) > 1 else None,
                        fmt="o" if key == "CSRNet" else ("s" if key == "yolo26m_default" else "^"),
                        color=METHOD_COLOR[key], markersize=4.5, capsize=2.5, linewidth=1.1,
                        label=label if i == 0 else None)
    ax.set_yticks(range(len(dom)), [f"{r.name} (n={int(r.n_images)}, śr. {pl(r.mean_true_count, 0)} kłosów)"
                                    for r in dom.itertuples()], fontsize=7.5)
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks, [pl(v, 1) if v < 1 else f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("MAE [kłosy] (skala logarytmiczna)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"zbiór {SPLIT_PL[split]}: domeny od najmniejszej średniej liczby kłosów na obraz", loc="left")
    fig.tight_layout()
    fig.legend(*ax.get_legend_handles_labels(), fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, f"porownanie_domeny_{split}")


def fig_compare_scatter(split: str = "validation") -> None:
    runs = [load_eval(SEED_RUNS[CSRNET_BEST][0], split)] + [load_eval(r, split) for r in YOLO_RUNS]
    runs[0]["name"] = f"CSRNet {CSRNET_BEST} (ziarno 42)"
    for r in runs[1:]:
        r["name"] = YOLO_RUNS[r["name"]]
    fig_scatter(runs, split, "_porownanie", colors=[METHOD_COLOR[k] for k in ["CSRNet", *YOLO_RUNS]])


def yolo_boxes(weights: Path, img: np.ndarray, threshold: float) -> np.ndarray:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    imgsz = int((getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 1024))
    res = model.predict(img[:, :, ::-1].copy(), imgsz=imgsz, conf=0.001, max_det=1000, verbose=False)[0]
    keep = res.boxes.conf.cpu().numpy() >= threshold
    return res.boxes.xyxy.cpu().numpy()[keep]


def fig_compare_worst(zip_path: Path, split: str = "validation") -> None:
    """Te same obrazy co na rysunku najgorszych przypadków CSRNet: adnotacje, mapa CSRNet, ramki obu YOLO."""
    csr_run = SEED_RUNS[CSRNET_BEST][0]
    picks = pick_worst(load_eval(csr_run, split)["pred"], 3, 1)
    model, cfg, device = load_csrnet(csr_run)
    df = load_split(zip_path, split)
    yolo = {}
    for run in YOLO_RUNS:
        ev = OUTPUTS / run / f"eval_{split}"
        yolo[run] = (OUTPUTS / run / "weights" / "best.pt",
                     json.loads((ev / "conf_threshold.json").read_text(encoding="utf-8"))["threshold"],
                     pd.read_csv(ev / f"predictions_{split}.csv").set_index("index"))
    rows = 2 + len(yolo)
    fig, axes = plt.subplots(rows, len(picks), figsize=(WIDTH, 2.05 * rows))
    for k, rec in enumerate(picks):
        img, dmap = csrnet_map(model, cfg, device, zip_path, split, int(rec.index))
        draw_boxes(axes[0, k], img, clip_boxes(df.loc[int(rec.index), "boxes"], 1024, 1024))
        axes[0, k].set_title(f"{rec.domain}\nadnotacje: {rec.true_count:.0f}", fontsize=7.5)
        axes[1, k].imshow(img)
        overlay(axes[1, k], np.clip(dmap, 0, None), extent=(0, 1024, 1024, 0))
        axes[1, k].set_title(f"CSRNet: {pl(dmap.sum())}", fontsize=7.5)
        for j, (run, (weights, thr, pred)) in enumerate(yolo.items()):
            boxes = yolo_boxes(weights, img, thr)
            ax = axes[2 + j, k]
            draw_boxes(ax, img, boxes, color=METHOD_COLOR[run])
            short = "YOLO, augm. domyślne" if run.endswith("default") else "YOLO, augm. jak CSRNet"
            ax.set_title(f"{short}: {len(boxes)}", fontsize=7)
            csv_count = pred.loc[int(rec.index), "pred_count"]
            print(f"  {rec.domain} {run}: {len(boxes)} ramek (CSV z Colaba: {csv_count:.0f})")
        for ax in axes[:, k]:
            image_axes(ax)
    fig.suptitle(f"najtrudniejsze obrazy CSRNet (zbiór {SPLIT_PL[split]}): adnotacje, mapa CSRNet i ramki YOLO "
                 "(próg pewności z walidacji)", fontsize=8)
    fig.tight_layout(h_pad=1.0)
    save(fig, f"porownanie_najgorsze_przypadki_{split}")


def run_compare(zip_path: Path) -> None:
    fig_compare_groups()
    fig_compare_domains()
    fig_compare_scatter()
    fig_compare_worst(zip_path)


def run_summary(zip_path: Path, worst_run: str) -> None:
    fig_ablation()
    fig_seed_groups()
    fig_seed_domains()
    fig_worst_cases(worst_run, zip_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("data", help="rysunki o danych (rozdz. 3)")
    d.add_argument("--data-zip", default=str(DEFAULT_ZIP))
    r = sub.add_parser("run", help="rysunki wyników treningów (rozdz. 5)")
    r.add_argument("--run", action="append", required=True, help="katalog treningu (można podać kilka razy)")
    r.add_argument("--split", choices=["validation", "test"], default="validation")
    r.add_argument("--tag", default="", help="dopisek do nazw plików, np. _smoke")
    s = sub.add_parser("summary", help="zestawienia całej serii CSRNet, seedy i najgorsze przypadki (rozdz. 5)")
    s.add_argument("--data-zip", default=str(DEFAULT_ZIP))
    s.add_argument("--worst-run", default="csrnet_geom_scale_cosine", help="model do rysunku najgorszych przypadków")
    c = sub.add_parser("compare", help="CSRNet vs YOLO: grupy, domeny, rozrzut, najgorsze przypadki (rozdz. 5)")
    c.add_argument("--data-zip", default=str(DEFAULT_ZIP))
    args = parser.parse_args()

    if args.mode == "data":
        run_data(Path(args.data_zip))
    elif args.mode == "compare":
        run_compare(Path(args.data_zip))
    elif args.mode == "summary":
        run_summary(Path(args.data_zip), args.worst_run)
    else:
        run_runs([Path(p) if Path(p).is_absolute() else ROOT / p for p in args.run], args.split, args.tag)


if __name__ == "__main__":
    main()
