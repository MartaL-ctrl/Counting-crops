"""Dataset GWHD 2021 (oryginalne wydanie z Zenodo: archiwum ZIP z obrazami i plikami CSV)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.density import box_sigmas, boxes_to_points, clip_boxes, density_map, downsample_density

# Statystyki ImageNet - wymagane, bo CSRNet używa wag VGG16 wytrenowanych na ImageNet.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ZIP_ROOT = "gwhd_2021/"
SPLIT_CSV = {"train": "competition_train.csv", "validation": "competition_val.csv", "test": "competition_test.csv"}
IMAGE_SIZE = 1024  # wszystkie obrazy GWHD 2021 mają 1024x1024 (sprawdzone dla 6515 plików)

# Profile augmentacji zbioru uczącego (wycinek ustawia osobno crop_size).
# scale       - (min, max): wycinek w losowej skali s z [min, max] (rozkład jednostajny), tzn.
#               kłosy pomniejszone (s < 1) albo powiększone (s > 1); None = bez skalowania,
# hflip_p     - prawdopodobieństwo odbicia w poziomie,
# rot90       - obrót wycinka o losową wielokrotność 90° (razem z odbiciem: 8 orientacji),
# brightness/contrast - maksymalna względna zmiana (0.15 = mnożnik z [0.85, 1.15]).
# Zakres skali geom_scale: mediany rozmiaru kłosa w 18 domenach zbioru uczącego wynoszą
# 0,75-1,72 mediany całego zbioru (stosunek skrajnych 2,3); 1,4 / 0,6 = 2,3.
#
# Augmentacja odpornościowa (geom_scale_robust, eksperyment uzupełniający z 6.12): geom_scale + przekształcenia
# celowane w przyczyny błędów na polach testowych (notebook 17: miękkie zdjęcia, zielone kłosy, prześwietlona gleba).
# Każde z prawdopodobieństwem *_p, na wycinku 256 px, po odbiciu/obrocie; mapa gęstości się nie zmienia:
# blur        - rozmycie Gaussa, σ ~ U[blur_sigma] px,
# motion      - rozmycie ruchu (poziomo albo pionowo), długość ~ U{motion_len} px,
# green       - przesunięcie barwy w stronę zieleni: kanał G × U[1; 1,2], R i B × U[0,85; 1],
# overexpose  - rozjaśnienie z prześwietleniem: wszystkie kanały × U[1,2; 1,8], obcięte do 255,
# jpeg        - kompresja JPEG o jakości ~ U{jpeg_quality}.
# Profile bez tych kluczy ich nie losują, więc dotychczasowe profile dają identyczne wycinki.
AUGMENTATION_PROFILES = {
    "crop_only": {"scale": None, "hflip_p": 0.0, "rot90": False, "brightness": 0.0, "contrast": 0.0},
    "thesis_aug": {"scale": None, "hflip_p": 0.5, "rot90": False, "brightness": 0.15, "contrast": 0.15},
    "geom_scale": {"scale": (0.6, 1.4), "hflip_p": 0.5, "rot90": True, "brightness": 0.0, "contrast": 0.0},
    "geom_scale_robust": {"scale": (0.6, 1.4), "hflip_p": 0.5, "rot90": True, "brightness": 0.0, "contrast": 0.0,
                          "blur_p": 0.4, "blur_sigma": (0.5, 2.5), "motion_p": 0.2, "motion_len": (5, 11),
                          "green_p": 0.3, "overexpose_p": 0.3, "jpeg_p": 0.3, "jpeg_quality": (30, 80)},
}


def robust_photometric(img: np.ndarray, aug: dict) -> np.ndarray:
    """Przekształcenia fotometryczne profilu odpornościowego na wycinku uint8 (H, W, 3); losowanie przez np.random."""
    from PIL import ImageFilter

    if np.random.rand() < aug["blur_p"]:
        img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(np.random.uniform(*aug["blur_sigma"]))))
    if np.random.rand() < aug["motion_p"]:
        k = int(np.random.randint(aug["motion_len"][0], aug["motion_len"][1] + 1))
        axis = int(np.random.randint(2))
        pad = [(0, 0), (0, 0), (0, 0)]
        pad[axis] = (k // 2, k - 1 - k // 2)
        a = np.pad(img.astype(np.float32), pad, mode="edge")
        c = np.cumsum(a, axis=axis)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
        n = img.shape[axis]
        img = ((np.take(c, range(k, k + n), axis=axis) - np.take(c, range(0, n), axis=axis)) / k).clip(0, 255).astype(np.uint8)
    if np.random.rand() < aug["green_p"]:
        gain = np.array([np.random.uniform(0.85, 1.0), np.random.uniform(1.0, 1.2), np.random.uniform(0.85, 1.0)], np.float32)
        img = (img.astype(np.float32) * gain).clip(0, 255).astype(np.uint8)
    if np.random.rand() < aug["overexpose_p"]:
        img = (img.astype(np.float32) * np.random.uniform(1.2, 1.8)).clip(0, 255).astype(np.uint8)
    if np.random.rand() < aug["jpeg_p"]:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=int(np.random.randint(aug["jpeg_quality"][0], aug["jpeg_quality"][1] + 1)))
        img = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return np.ascontiguousarray(img)
KERNELS = ("fixed", "box")  # stała sigma | sigma z wymiarów ramki (box_sigmas)

# W CSV trzy nazwy plików występują dwukrotnie (w dwóch domenach, z różnymi ramkami), a w ZIP
# są trzy pliki, do których nie odwołuje się żaden wiersz. Przypisanie ustalono wzrokowo
# (ramki pasują do kłosów tylko na jednym z obrazów) - szczegóły w docs/dane_gwhd.md.
NAME_FIXES = {
    ("d88963636d49127bda0597ef73f1703e92d6f111caefc44902d5932b8cd3fa94.png", "Arvalis_10"):
        "8cc5870f73527da07937acc806002e1272e6200095c656ca326a680a90fab507.png",
    ("1961bcf453d5b2206c428c1c14fe55d1f26f3c655db0a2b6a83094476e8edb5b.png", "Arvalis_10"):
        "b588e1b55fbf8c4c6af08886013c0c36b70dd617fb1a5070829295a5c3ab31a8.png",
    ("da9846512ff19b8cd7278c8c973f75d36de8c4eb4e593b8285f6821aae1f4203.png", "CIMMYT_1"):
        "094dcc9098204e6f751504515f3b0a7b5f5ad500a8bd2ec10124ed3d4fdbb6ed.png",
}


def parse_boxes(text: str) -> np.ndarray:
    """``"x1 y1 x2 y2;x1 y1 x2 y2;..."`` -> tablica ``(N, 4)``; ``"no_box"`` -> ``(0, 4)``."""
    text = str(text).strip()
    if text == "no_box":
        return np.zeros((0, 4), dtype=np.float32)
    return np.array([[float(v) for v in b.split()] for b in text.split(";") if b.strip()],
                    dtype=np.float32).reshape(-1, 4)


def load_split(zip_path: str | Path, split: str) -> pd.DataFrame:
    """Adnotacje podziału (train/validation/test) z pliku CSV w archiwum.

    Kolumny: ``image_name`` (plik w ``gwhd_2021/images/``, po poprawkach z ``NAME_FIXES``),
    ``domain``, ``boxes`` (surowe ramki xyxy), ``n_boxes_raw``, ``points`` (środki ramek
    przyciętych do obrazu), ``sizes`` (szerokość i wysokość tych samych ramek, ``(N, 2)``,
    w kolejności punktów) i ``count`` (liczba kłosów = liczba punktów).
    """
    with zipfile.ZipFile(zip_path) as zf, zf.open(ZIP_ROOT + SPLIT_CSV[split]) as f:
        df = pd.read_csv(f)
    df["image_name"] = [NAME_FIXES.get((n, d), n) for n, d in zip(df["image_name"], df["domain"])]
    if df["image_name"].duplicated().any():
        raise ValueError(f"powtórzone nazwy obrazów w {split}: {df.loc[df.image_name.duplicated(), 'image_name'].tolist()}")
    df["boxes"] = df["BoxesString"].map(parse_boxes)
    df["n_boxes_raw"] = df["boxes"].map(len)
    clipped = [clip_boxes(b, IMAGE_SIZE, IMAGE_SIZE) for b in df["boxes"]]
    df["points"] = [boxes_to_points(b) for b in clipped]
    df["sizes"] = [np.stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1) for b in clipped]
    df["count"] = df["points"].map(len)
    return df.drop(columns="BoxesString")


class GWHDDensityDataset(Dataset):
    """Próbki: obraz (znormalizowany tensor), mapa gęstości i liczba kłosów.

    Tryb treningowy (``crop_size`` podany): losowy wycinek ``crop_size x crop_size``
    (opcjonalnie z losową skalą), a potem przekształcenia z profilu ``augmentation``
    (``AUGMENTATION_PROFILES``). Tryb ewaluacji (``crop_size=None``): cały obraz 1024x1024,
    bez augmentacji.

    Przy skalowaniu współrzędne punktów i wymiary ramek są mnożone przez ten sam
    współczynnik co obraz, a mapa jest liczona dopiero z przeskalowanych punktów, więc jej
    suma nadal równa się liczbie kłosów. Przy stałej sigmie jądro ma tę samą szerokość
    w pikselach niezależnie od skali; przy jądrze z ramek rośnie i maleje razem z kłosem.

    Odbicie i obrót są wykonywane na obrazie i na gotowej mapie gęstości. Jest to
    równoważne liczeniu mapy z przekształconych punktów (jądro Gaussa jest symetryczne
    względem osi obrazu, a obrót o 90° zamienia sigmę poziomą z pionową tak samo jak
    zamienia boki ramki), a nie wymaga przeliczania współrzędnych na granicach pikseli.
    Jasność i kontrast zmieniają tylko obraz.

    Jądro (``kernel``): ``"fixed"`` - stała ``sigma`` dla każdego kłosa; ``"box"`` - sigma
    pozioma i pionowa z wymiarów ramki (``box_sigmas``, ``box_sigma_factor``), wtedy
    ``sigma`` nie jest używana.

    Mapa gęstości jest liczona z punktów leżących w wycinku, więc jej suma jest
    dokładnie równa liczbie kłosów w wycinku (``count``). Mapa ma rozdzielczość
    zmniejszoną ``downsample`` razy (CSRNet: 8) i NIE jest skalowana - ewentualne
    mnożenie przez stałą odbywa się w kodzie treningowym.

    Obrazy są czytane z archiwum ZIP przy każdym wywołaniu (bez rozpakowywania, bez
    trzymania 10 GB w RAM). Każdy proces roboczy DataLoadera otwiera własny uchwyt do ZIP.
    """

    def __init__(
        self,
        zip_path: str | Path,
        split: str,
        sigma: float,
        crop_size: int | None = None,
        downsample: int = 8,
        indices: Sequence[int] | None = None,
        augmentation: str = "crop_only",
        kernel: str = "fixed",
        box_sigma_factor: float = 0.25,
        return_points: bool = False,
    ) -> None:
        if crop_size is not None and crop_size % downsample:
            raise ValueError(f"crop_size={crop_size} musi być podzielny przez downsample={downsample}")
        if augmentation not in AUGMENTATION_PROFILES:
            raise ValueError(f"nieznany profil augmentacji {augmentation!r}; dostępne: {list(AUGMENTATION_PROFILES)}")
        if crop_size is None and augmentation != "crop_only":
            raise ValueError("augmentacja tylko w trybie treningowym (crop_size podany); ewaluacja: crop_only")
        if kernel not in KERNELS:
            raise ValueError(f"nieznane jądro {kernel!r}; dostępne: {list(KERNELS)}")
        scale = AUGMENTATION_PROFILES[augmentation]["scale"]
        if scale is not None and round(crop_size / scale[0]) > IMAGE_SIZE:
            raise ValueError(f"wycinek {crop_size} przy skali x{scale[0]} wymaga obszaru większego niż obraz")
        df = load_split(zip_path, split)
        # numery obrazów w całym podziale (stabilne identyfikatory do zapisu predykcji)
        self.source_indices: list[int] = list(indices) if indices is not None else list(range(len(df)))
        df = df.iloc[self.source_indices].reset_index(drop=True)

        self.zip_path = str(zip_path)
        self.image_names: list[str] = df["image_name"].tolist()
        self.points: list[np.ndarray] = df["points"].tolist()
        self.sizes: list[np.ndarray] = df["sizes"].tolist()
        self.domains: list[str] = df["domain"].tolist()
        self.sigma = sigma
        self.kernel = kernel
        self.box_sigma_factor = box_sigma_factor
        self.crop_size = crop_size
        self.downsample = downsample
        self.augmentation = augmentation
        self.aug = AUGMENTATION_PROFILES[augmentation]
        # True: próbka zawiera też współrzędne środków kłosów w wycinku (po odbiciu/obrocie), np. dla straty DM-Count
        self.return_points = return_points
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        self._zip: zipfile.ZipFile | None = None

    def __getstate__(self) -> dict:
        # uchwyt do ZIP nie może być kopiowany do procesów roboczych (Windows: pickle)
        state = self.__dict__.copy()
        state["_zip"] = None
        return state

    def __len__(self) -> int:
        return len(self.image_names)

    def read_image(self, idx: int) -> np.ndarray:
        """Obraz ``idx`` jako tablica ``(H, W, 3)`` uint8."""
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        data = self._zip.read(ZIP_ROOT + "images/" + self.image_names[idx])
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))

    def __getitem__(self, idx: int) -> dict:
        img = self.read_image(idx)
        h, w = img.shape[:2]
        if (h, w) != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"{self.image_names[idx]}: rozmiar {(h, w)}, oczekiwano {IMAGE_SIZE}x{IMAGE_SIZE}")
        points, sizes = self.points[idx], self.sizes[idx]

        if self.crop_size is not None:
            cs = self.crop_size
            # Skala s: z oryginału wycinamy obszar region = cs / s i skalujemy go do cs x cs.
            # Daje to ten sam wynik co przeskalowanie całego obrazu i wycięcie cs x cs,
            # ale skaluje tylko wycinek (ok. 2x szybciej na próbkę).
            region = cs
            if self.aug["scale"] is not None:
                region = int(round(cs / np.random.uniform(*self.aug["scale"])))
            # np.random (a nie torch) - ziarno w procesach roboczych ustawia seed_worker
            top = np.random.randint(0, h - region + 1)
            left = np.random.randint(0, w - region + 1)
            img = img[top:top + region, left:left + region]
            inside = (
                (points[:, 0] >= left) & (points[:, 0] < left + region)
                & (points[:, 1] >= top) & (points[:, 1] < top + region)
            )
            points = points[inside] - np.array([left, top], dtype=np.float32)
            sizes = sizes[inside]
            if region != cs:
                img = np.asarray(Image.fromarray(img).resize((cs, cs), Image.BILINEAR))
                points, sizes = points * (cs / region), sizes * (cs / region)
            h = w = cs

        if h % self.downsample or w % self.downsample:
            raise ValueError(f"rozmiar obrazu {(h, w)} niepodzielny przez {self.downsample}")

        sigmas = box_sigmas(sizes, self.box_sigma_factor) if self.kernel == "box" else None
        density = downsample_density(density_map(points, h, w, self.sigma, sigmas), self.downsample)

        # Losowania tylko dla włączonych przekształceń: crop_only zużywa liczby losowe tak
        # samo jak kod sprzed dodania profili, więc daje identyczne wycinki.
        if self.aug["hflip_p"] > 0 and np.random.rand() < self.aug["hflip_p"]:
            img = img[:, ::-1]
            density = density[:, ::-1]  # mapa (H/ds, W/ds): odbicie po szerokości
            points = np.stack([w - points[:, 0], points[:, 1]], axis=1) if len(points) else points
        if self.aug["rot90"]:
            k = np.random.randint(4)  # obraz (H, W, 3) i mapa (H, W): obrót w osiach 0-1
            img = np.rot90(img, k)
            density = np.rot90(density, k)
            for _ in range(k):  # np.rot90 = obrót przeciwnie do ruchu wskazówek: (x, y) -> (y, W - x)
                points = np.stack([points[:, 1], w - points[:, 0]], axis=1) if len(points) else points
        if self.aug.get("blur_p", 0) > 0:
            img = robust_photometric(np.ascontiguousarray(img), self.aug)

        image = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0  # (3, H, W), 0..1
        if self.aug["brightness"] > 0:
            b = self.aug["brightness"]
            image = (image * np.random.uniform(1 - b, 1 + b)).clamp(0, 1)
        if self.aug["contrast"] > 0:
            c = self.aug["contrast"]
            # kontrast względem średniej jasności obrazu (jak w torchvision: szarość ITU-R 601)
            gray_mean = (0.299 * image[0] + 0.587 * image[1] + 0.114 * image[2]).mean()
            image = ((image - gray_mean) * np.random.uniform(1 - c, 1 + c) + gray_mean).clamp(0, 1)
        image = (image - self.mean) / self.std
        return {
            "image": image,
            "density": torch.from_numpy(density.copy()).unsqueeze(0),  # (1, H/ds, W/ds)
            "count": torch.tensor(len(points), dtype=torch.float32),
            **({"points": torch.from_numpy(np.asarray(points, dtype=np.float32).reshape(-1, 2))} if self.return_points else {}),
            "domain": self.domains[idx],
            "index": self.source_indices[idx],
        }
