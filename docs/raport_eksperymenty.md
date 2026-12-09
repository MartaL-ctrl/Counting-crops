# Raport z eksperymentów: liczenie kłosów pszenicy (CSRNet i YOLO) – stan na 2026-11-17, sekcja 13: stan na 2026-11-30

Praca inżynierska: **„Ocena metody estymacji liczby kłosów pszenicy opartej na mapach gęstości
z wykorzystaniem uczenia maszynowego”** (AGH, WIEiT; promotor: dr inż. Marcin Pietroń).
Repozytorium: `MartaL-ctrl/Counting-crops`.

Dokument zbiera wszystko, co zrobiono do tej pory: dane, metodykę, kod, decyzje z uzasadnieniem,
przebieg eksperymentów i wyniki. Służy jako materiał źródłowy do napisania rozdziałów o danych,
metodzie, eksperymentach i wynikach oraz do samodzielnego przeglądu.

---

## 0. Zasady dla piszącego (ważne)

1. **Wszystkie liczby w sekcjach 6–7 pochodzą z prawdziwych treningów i ocen na zbiorze
   walidacyjnym** (1476 obrazów). Wolno je podawać jako wyniki.
2. **Zbiór testowy nie był jeszcze użyty** (ani do treningu, ani do oceny). Nie ma żadnych wyników
   testowych. Test zostanie użyty raz, na końcu, do oceny wybranych modeli CSRNet i YOLO.
3. **YOLO: dwa warianty wytrenowane i ocenione na walidacji** (sekcje 9.6–9.7, stan na 2026-11-18).
   Wyników testowych YOLO, tak jak CSRNet, jeszcze nie ma.
4. **Nie wolno twierdzić, że metoda map gęstości wygra z detekcją.** Porównanie dopiero będzie.
5. Terminologia: **„kłosy”** (nie „rośliny”). Liczbę kłosów na obrazie nazywamy „liczbą kłosów
   na obraz”. **Nie nazywamy jej „zagęszczeniem fizycznym”**, bo obrazy różnych domen mają różną
   skalę (GSD), więc liczba kłosów na obraz nie jest gęstością na m².
6. MAE/RMSE (liczenie) raportujemy **osobno** od mAP (jakość ramek detekcji).
7. Model i hiperparametry wybieramy **tylko na walidacji**. Nigdy na teście.
8. Każdy wariant był trenowany z jednym ziarnem losowości (seed 42), oprócz dwóch wariantów
   powtórzonych z 3 ziarnami (sekcja 6.6). Różnice rzędu 0,3–0,5 MAE między pojedynczymi
   treningami są na poziomie szumu (sekcja 6.6) i nie należy ich interpretować jako przewagi.

---

## 1. Cel i pytania badawcze

**Cel:** ocena metody liczenia kłosów pszenicy na zdjęciach z pola opartej na **mapach gęstości**
(sieć CSRNet) i porównanie jej z metodą opartą na **detekcji obiektów** (YOLO) na tych samych
obrazach testowych.

- **Mapa gęstości:** sieć przewiduje obraz, w którym każdy kłos jest „rozmytą plamką” o sumie 1.
  Liczba kłosów = suma mapy. Sieć nie musi wskazywać każdego kłosa osobno, co pomaga przy kłosach
  zachodzących na siebie.
- **Detekcja:** sieć zaznacza każdy kłos ramką. Liczba kłosów = liczba ramek (powyżej progu pewności).

Pytania:
1. Jak dokładnie CSRNet liczy kłosy na GWHD 2021 i co wpływa na jakość (augmentacja, kształt jądra
   mapy, rozmiar wycinka, harmonogram uczenia)?
2. Jak wypada w porównaniu z detektorem YOLO, łącznie i w grupach obrazów o różnej liczbie kłosów
   oraz w poszczególnych domenach?

Metryki liczenia (na obraz): MAE, RMSE i średni błąd ze znakiem. Dla YOLO dodatkowo, osobno, mAP.

---

## 2. Dane: GWHD 2021

Pełny opis (z błędami wydania i tabelami domen) jest w `docs/dane_gwhd.md`. Najważniejsze:

| | |
|---|---|
| Zbiór | Global Wheat Head Dataset 2021, wersja 1.0, Zenodo (rekord 5092309, DOI 10.5281/zenodo.5092309), licencja CC BY 4.0 |
| Plik | `gwhd_2021.zip`, 10,2 GB, MD5 `22b4b542c9ae7e056d7fcdeae9ecaed5` (zgodne z Zenodo), pobrany 2026-11-08 |
| Obrazy | 6515, wszystkie 1024 × 1024 px, RGB; 4978 PNG + 1537 JPEG (q≈95) zapisanych z rozszerzeniem .png |
| Adnotacje | ramki `x_min y_min x_max y_max` (px), obrazy bez kłosów oznaczone `no_box` (125 obrazów) |
| Podział | oficjalny podział konkursu Global Wheat Challenge 2021 (`competition_{train,val,test}.csv`) |

| Podział | Obrazy | Kłosy | Średnio / obraz | Mediana | Maks. | Domeny | Kraje |
|---|---:|---:|---:|---:|---:|---:|---|
| uczący (train) | 3657 | 163 690 | 44,76 | 45 | 129 | 18 | Francja, Szwajcaria, W. Brytania, Norwegia, Belgia |
| walidacyjny | 1476 | 44 347 | 30,05 | 28 | 179 | 11 | Japonia, Kanada, Australia, Chiny |
| testowy | 1382 | 67 424 | 48,79 | 46 | 190 | 18 | USA, Australia, Meksyk, Chiny, Japonia, Sudan |

- **Domena** = jedna sesja pomiarowa (ta sama instytucja, miejsce, data, sprzęt). Domeny są rozłączne
  między podziałami, więc walidacja i test mierzą też uogólnianie na nowe lokalizacje.
- **Wybór podziału GWC 2021 zamiast WILDS:** gotowy, oficjalny, przeznaczony do porównywania metod
  liczenia/lokalizacji; brak przecieku; powtarzalność. WILDS służy badaniu zmiany domeny, co nie jest
  głównym celem pracy.
- **Wykryte błędy wydania i ich obsługa** (szczegóły w `docs/dane_gwhd.md`, sekcja 6):
  - 3 nazwy plików przypisane w CSV do dwóch różnych obrazów; poprawne przypisanie ustalone wzrokowo
    (`NAME_FIXES` w `src/dataset.py`);
  - 19 ramek w domenie CIMMYT_3 (test) wychodzi poza obraz → przycięcie do obrazu, 7 ramek o zerowym
    polu po przycięciu odrzucone;
  - duplikat obrazu w teście (Terraref_2) z różnymi adnotacjami – pozostawiony (wpływ pomijalny);
  - niespójności w metadanych (np. ETHZ_1 z lokalizacją „Usask”).
- Wcześniej używana kopia z Hugging Face (parquet) została porzucona: obrazy przekodowane do JPEG q≈75,
  brak 3 obrazów, inny format ramek. Wszystkie wyniki w tym raporcie są na oryginale z Zenodo.
- **Rozmiar kłosów:** mediana ramki 73 × 67 px (train), 88 × 87 px (walidacja), 48 × 47 px (test).
  Mediany w 18 domenach uczących: 52–120 px (0,75–1,72 mediany całości, stosunek skrajnych 2,3).

### 2.1 Grupy według liczby kłosów na obraz

Progi to **tercyle** liczby kłosów w całym zbiorze uczącym (`numpy.quantile`, kwantyle 1/3 i 2/3):
**34 i 54**. Obraz trafia do grupy, gdy próg_dolny < liczba ≤ próg_górny. Test nie był użyty do progów.

| Grupa | uczący | walidacyjny | testowy |
|---|---|---|---|
| ≤ 34 kłosy | 1236 (33,8%) | 1156 (78,3%) | 421 (30,5%) |
| 35–54 | 1215 (33,2%) | 266 (18,0%) | 440 (31,8%) |
| > 54 | 1206 (33,0%) | 54 (3,7%) | 521 (37,7%) |

**Ważna konsekwencja:** walidacja jest silnie niezbalansowana (78% obrazów ma ≤ 34 kłosy, tylko 54
obrazy mają > 54), a test ma przewagę obrazów gęstych. Wybór modelu na walidacyjnym MAE premiuje
dokładność na obrazach rzadkich. Dlatego wyniki raportujemy zawsze także w grupach i w domenach.

---

## 3. Metoda: CSRNet i mapy gęstości

### 3.1 Od ramek do mapy gęstości

1. Ramki z CSV są przycinane do obrazu (`clip_boxes`), ramki o zerowym polu odrzucane.
2. Kłos = **środek ramki** (`boxes_to_points`). Liczba referencyjna = liczba ramek po przycięciu.
3. W każdym punkcie umieszczane jest jądro Gaussa znormalizowane do sumy 1:
   - **wariant podstawowy (`fixed`)**: stała σ = 10 px (jądro obcięte na 3σ). Wartość przyjęta jako
     hipoteza wyjściowa (mediana ramki ok. 70 px, więc plamka ±2σ = ±20 px leży w środku kłosa),
     nie wynik strojenia;
   - **wariant `box`**: jądro anizotropowe, σx = 0,25 · szerokość ramki, σy = 0,25 · wysokość
     (minimum 2 px); ramka zawiera wtedy ok. 91% masy jądra.
4. Jądro przycięte krawędzią obrazu jest ponownie normalizowane do sumy 1 (kłos przy krawędzi liczy
   się jako cały) – suma mapy jest zawsze dokładnie równa liczbie kłosów.
5. Mapa jest zmniejszana 8× przez **sumowanie** bloków 8 × 8 (dopasowanie do wyjścia CSRNet; sumowanie
   zachowuje liczbę kłosów).
6. Cel w treningu = mapa × `density_scale` = 100 (wartości mapy są bardzo małe; skalowanie poprawia
   numerykę uczenia, przy predykcji suma wyjścia jest dzielona przez 100).

`src/density.py`:

```python
def gaussian_kernel(sigma: float, truncate: float = 3.0) -> np.ndarray:
    """Kwadratowe jądro Gaussa o promieniu ``ceil(truncate * sigma)``, znormalizowane do sumy 1."""
    if sigma <= 0:
        raise ValueError(f"sigma musi być dodatnia, podano {sigma}")
    radius = int(np.ceil(truncate * sigma))
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    g = np.exp(-(ax**2) / (2 * sigma**2))
    kernel = np.outer(g, g)
    return (kernel / kernel.sum()).astype(np.float32)


def anisotropic_gaussian_kernel(sigma_x: float, sigma_y: float, truncate: float = 3.0) -> np.ndarray:
    """Jądro Gaussa o osobnych sigmach w poziomie i pionie (osie jądra = osie obrazu).

    Wymiary ``(2*ry + 1, 2*rx + 1)``, gdzie ``r = ceil(truncate * sigma)``; suma = 1.
    """
    if sigma_x <= 0 or sigma_y <= 0:
        raise ValueError(f"sigmy muszą być dodatnie, podano {sigma_x}, {sigma_y}")
    rx, ry = int(np.ceil(truncate * sigma_x)), int(np.ceil(truncate * sigma_y))
    gx = np.exp(-(np.arange(-rx, rx + 1, dtype=np.float64) ** 2) / (2 * sigma_x**2))
    gy = np.exp(-(np.arange(-ry, ry + 1, dtype=np.float64) ** 2) / (2 * sigma_y**2))
    kernel = np.outer(gy, gx)
    return (kernel / kernel.sum()).astype(np.float32)


def box_sigmas(sizes: np.ndarray, factor: float, min_sigma: float = 2.0) -> np.ndarray:
    """Sigmy ``(N, 2)`` ``[sigma_x, sigma_y]`` z wymiarów ramek ``(N, 2)`` ``[szerokość, wysokość]``.

    ``sigma = factor * bok`` (dolne ograniczenie ``min_sigma``). Dla ``factor = 0.25`` ramka
    sięga ±2 sigma od środka, czyli zawiera ok. 91% masy jądra (0,954 w każdej osi).
    Ramki są równoległe do osi obrazu, więc kłos leżący poziomo (szeroka ramka) dostaje
    plamkę wydłużoną w poziomie; ukośnego ułożenia ramka nie opisuje.
    """
    sizes = np.asarray(sizes, dtype=np.float32).reshape(-1, 2)
    return np.maximum(sizes * factor, min_sigma)


def density_map(points: np.ndarray, height: int, width: int, sigma: float,
                sigmas: np.ndarray | None = None) -> np.ndarray:
    """Tworzy mapę gęstości ``(height, width)``, w której suma = liczba punktów.

    - ``sigmas`` (``(N, 2)``, z ``box_sigmas``): osobne jądro dla każdego punktu, ``sigma``
      jest wtedy ignorowana. Bez ``sigmas``: jedno jądro o stałej ``sigma`` dla wszystkich.
    - Punkty poza obrazem są pomijane (nie wnoszą nic do mapy).
    - Jądro przycięte krawędzią obrazu jest ponownie normalizowane do sumy 1,
      więc kłos przy krawędzi liczy się jako cały (decyzja do opisania w pracy).
    """
    density = np.zeros((height, width), dtype=np.float32)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) == 0:
        return density
    if sigmas is not None and len(sigmas) != len(points):
        raise ValueError(f"{len(sigmas)} par sigm dla {len(points)} punktów")

    fixed = gaussian_kernel(sigma) if sigmas is None else None
    for i, (x, y) in enumerate(points):
        if not (0 <= x < width and 0 <= y < height):
            continue
        kernel = fixed if sigmas is None else anisotropic_gaussian_kernel(*sigmas[i])
        ry, rx = kernel.shape[0] // 2, kernel.shape[1] // 2
        col, row = int(x), int(y)
        top, bottom = max(row - ry, 0), min(row + ry + 1, height)
        left, right = max(col - rx, 0), min(col + rx + 1, width)
        piece = kernel[top - row + ry:bottom - row + ry, left - col + rx:right - col + rx]
        density[top:bottom, left:right] += piece / piece.sum()
    return density
```

`src/density.py`:

```python
def downsample_density(density: np.ndarray, factor: int) -> np.ndarray:
    """Zmniejsza mapę ``factor`` razy przez sumowanie bloków ``factor x factor``.

    Sumowanie (a nie uśrednianie czy interpolacja) zachowuje dokładnie sumę mapy,
    czyli liczbę obiektów. Wymiary mapy muszą być podzielne przez ``factor``.
    """
    h, w = density.shape
    if h % factor or w % factor:
        raise ValueError(f"wymiary mapy {density.shape} niepodzielne przez {factor}")
    return density.reshape(h // factor, factor, w // factor, factor).sum(axis=(1, 3))
```

### 3.2 Model CSRNet

CSRNet (Li, Zhang, Chen, CVPR 2018):
- **frontend:** pierwsze 10 warstw splotowych VGG-16 (do conv4_3, 3 warstwy max pooling) z wagami
  ImageNet (`torchvision`, `VGG16_Weights.IMAGENET1K_V1`); wyjście ma 1/8 rozdzielczości wejścia;
- **backend:** 6 splotów 3 × 3 z dylatacją 2, kanały 512, 512, 512, 256, 128, 64 (ReLU) – większe pole
  widzenia bez dalszego zmniejszania rozdzielczości;
- **wyjście:** splot 1 × 1 do 1 kanału, bez aktywacji. Backend i wyjście inicjalizowane N(0; 0,01), bias 0.

`src/model.py`:

```python
class CSRNet(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        # features[:23] = conv1_1 ... conv4_3 + ReLU (10 konwolucji, 3 max-pool)
        self.frontend = vgg16(weights=weights).features[:23]

        layers: list[nn.Module] = []
        in_ch = 512
        for out_ch in BACKEND_CHANNELS:
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2), nn.ReLU(inplace=True)]
            in_ch = out_ch
        self.backend = nn.Sequential(*layers)
        self.output = nn.Conv2d(in_ch, 1, 1)

        # backend i wyjście: inicjalizacja jak w oryginalnym CSRNet (N(0, 0.01), bias 0)
        for m in [*self.backend.modules(), self.output]:
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.backend(self.frontend(x)))
```

### 3.3 Zbiór danych i augmentacja (PyTorch `Dataset`)

- Obrazy są czytane **bezpośrednio z archiwum ZIP** (bez rozpakowywania 10 GB); każdy proces
  roboczy DataLoadera otwiera własny uchwyt.
- **Trening:** z każdego obrazu uczącego jeden losowy wycinek `crop_size × crop_size` (domyślnie 256)
  na epokę, potem przekształcenia z profilu augmentacji. Mapa liczona jest z punktów leżących w wycinku.
- **Ewaluacja:** cały obraz 1024 × 1024, bez augmentacji.
- Normalizacja ImageNet (średnia i odchylenie kanałów).

Profile augmentacji (tylko zbiór uczący):

| profil | skala wycinka | odbicie poziome | obrót o 90° | jasność | kontrast |
|---|---|---|---|---|---|
| `crop_only` | – | – | – | – | – |
| `thesis_aug` | – | p = 0,5 | – | mnożnik U[0,85; 1,15] | mnożnik U[0,85; 1,15] |
| `geom_scale` | s ~ U[0,6; 1,4] | p = 0,5 | k·90°, k ∈ {0,1,2,3} | – | – |

- **Skala w `geom_scale`:** z oryginału wycinany jest obszar `region = round(256 / s)`, który jest
  skalowany (dwuliniowo) do 256 × 256; współrzędne punktów i wymiary ramek są mnożone przez ten sam
  współczynnik, a mapa liczona z przeskalowanych punktów (suma = liczba kłosów). s < 1 pomniejsza kłosy
  (więcej kłosów w wycinku), s > 1 powiększa.
- Odbicie i obrót wykonywane są na obrazie i gotowej mapie (równoważne liczeniu mapy z przekształconych
  punktów, bo jądro jest symetryczne względem osi obrazu, a obrót zamienia σx z σy tak jak boki ramki).
- Jasność i kontrast zmieniają tylko obraz (kontrast względem średniej szarości ITU-R 601).

`src/dataset.py`:

```python
AUGMENTATION_PROFILES = {
    "crop_only": {"scale": None, "hflip_p": 0.0, "rot90": False, "brightness": 0.0, "contrast": 0.0},
    "thesis_aug": {"scale": None, "hflip_p": 0.5, "rot90": False, "brightness": 0.15, "contrast": 0.15},
    "geom_scale": {"scale": (0.6, 1.4), "hflip_p": 0.5, "rot90": True, "brightness": 0.0, "contrast": 0.0},
}
```

`src/dataset.py`:

```python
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
        if self.aug["rot90"]:
            k = np.random.randint(4)  # obraz (H, W, 3) i mapa (H, W): obrót w osiach 0-1
            img = np.rot90(img, k)
            density = np.rot90(density, k)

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
            "domain": self.domains[idx],
            "index": self.source_indices[idx],
        }
```

### 3.4 Trening

| ustawienie | wartość | uzasadnienie |
|---|---|---|
| strata | MSE między mapą przewidzianą a referencyjną (×100) | standard dla CSRNet |
| optymalizator | Adam, lr = 1·10⁻⁵, bez weight decay | punkt startowy (nie wynik strojenia); zbieżność sprawdzona testem przeuczenia jednej porcji danych |
| harmonogram lr | stały albo cosinusowy (CosineAnnealingLR, T_max = 60 epok, krok po epoce, lr → ~0) | cosinus: Loshchilov i Hutter, SGDR, ICLR 2017 (wariant bez restartów) |
| batch | 4 wycinki | pamięć GPU T4 |
| epoki | 60, walidacja co 2 epoki i w ostatniej (30 ocen) | budżet czasu Colaba (ok. 6,3–6,5 h na trening) |
| walidacja | wszystkie 1476 obrazów walidacyjnych w pełnej rozdzielczości | |
| zapisywane modele | `best.pt` (najniższe val MAE) i `last.pt` (co epokę) | |
| powtarzalność | seed dla random, NumPy, PyTorch i DataLoadera; deterministyczne cuDNN | wyniki identyczne bit po bicie tylko na tym samym sprzęcie i wersjach bibliotek |
| wznawianie | checkpoint zawiera model, optymalizator, harmonogram, stany generatorów losowych i konfigurację; zapis atomowy | Colab rozłącza sesje |

`train.py`:

```python
def train_one_epoch(model, loader, optimizer, device, scale: float) -> float:
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["density"].to(device) * scale
        preds = model(images)
        assert preds.shape == targets.shape, f"wyjście {preds.shape} != cel {targets.shape}"
        loss = F.mse_loss(preds, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * images.size(0)
        n += images.size(0)
    return total / n


@torch.no_grad()
def evaluate(model, dataset, device, scale: float,
             progress_every: int | None = None) -> tuple[dict[str, float], list[dict]]:
    """Liczenie na całych obrazach (po jednym). Zwraca metryki i predykcje per obraz.

    ``progress_every``: co ile obrazów wypisać postęp i szacowany czas do końca (None - nie wypisuje).
    """
    model.eval()
    rows = []
    start = time.time()
    for i in range(len(dataset)):
        if progress_every and i > 0 and i % progress_every == 0:
            left = (time.time() - start) / i * (len(dataset) - i)
            print(f"{time.strftime('%H:%M')}  {i}/{len(dataset)} obrazów, zostało ok. {left / 60:.0f} min",
                  flush=True)
        s = dataset[i]
        pred = model(s["image"].unsqueeze(0).to(device)).sum().item() / scale
        rows.append({"index": s["index"], "domain": s["domain"], "true_count": s["count"].item(),
                     "pred_count": pred, "abs_error": abs(pred - s["count"].item())})
    metrics = count_metrics([r["pred_count"] for r in rows], [r["true_count"] for r in rows])
    return metrics, rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
```

Fragment pętli głównej (harmonogram, ocena, zapis checkpointów):

`train.py`:

```python
    # --- model ---
    model = CSRNet(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # constant: lr bez zmian; cosine: lr maleje po cosinusie od cfg["lr"] (epoka 1) prawie do 0 (ostatnia)
    # (Loshchilov i Hutter, SGDR, 2017 - wariant bez restartów); krok harmonogramu po każdej epoce
    lr_schedule = cfg.get("lr_schedule", "constant")
    if lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"nieznany lr_schedule {lr_schedule!r}; dostępne: {list(LR_SCHEDULES)}")
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
                 if lr_schedule == "cosine" else None)

    start_epoch, best_mae = 1, math.inf
    history = []
    if args.resume:
        ckpt = load_checkpoint(resolve(args.resume), map_location=device)
        if ckpt["config"] != cfg:
            print("UWAGA: konfiguracja różni się od zapisanej w checkpoincie")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_mae = ckpt["epoch"] + 1, ckpt["best_val_mae"]
        set_rng_state(ckpt["rng"])
        loader_gen.set_state(ckpt["loader_generator"].cpu())
        # wiersze historii z epok, które zostaną powtórzone, są usuwane
        history = [r for r in read_history(out_dir / "history.csv") if int(r["epoch"]) < start_epoch]
        print(f"Wznowienie od epoki {start_epoch} (najlepsze val MAE: {best_mae:.3f})")
    else:
        with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    print(f"Urządzenie: {device} | train: {len(train_ds)} obrazów | val: {len(val_ds)} obrazów")

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]  # lr użyty w tej epoce
        train_loss = train_one_epoch(model, loader, optimizer, device, scale)
        if scheduler is not None:
            scheduler.step()
        row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_mae": "", "val_mae": "", "val_rmse": ""}

        val_metrics = None
        if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            val_metrics, val_rows = evaluate(model, val_ds, device, scale)
            row.update(val_mae=val_metrics["mae"], val_rmse=val_metrics["rmse"])
            if train_eval_ds is not None:
                row["train_mae"] = evaluate(model, train_eval_ds, device, scale)[0]["mae"]

        row["epoch_time_s"] = round(time.time() - t0, 1)
        history.append(row)

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_val_mae": best_mae,
            "val_metrics": val_metrics,
            "config": cfg,
            "rng": get_rng_state(),
            "loader_generator": loader_gen.get_state(),
        }
        if val_metrics is not None and val_metrics["mae"] < best_mae:
            best_mae = state["best_val_mae"] = val_metrics["mae"]
            save_checkpoint(out_dir / "best.pt", state)
            write_csv(out_dir / "predictions_val_best.csv", val_rows, list(val_rows[0]))
        save_checkpoint(out_dir / "last.pt", state)
        write_csv(out_dir / "history.csv", history, HISTORY_FIELDS)

        msg = f"epoka {epoch:3d} | loss {train_loss:.5f} | {row['epoch_time_s']}s"
        if val_metrics is not None:
            msg += f" | val MAE {val_metrics['mae']:.2f} RMSE {val_metrics['rmse']:.2f}"
            if row["train_mae"] != "":
                msg += f" | train MAE {row['train_mae']:.2f}"
        print(msg, flush=True)
```

### 3.5 Ewaluacja

- Predykcja dla obrazu = suma przewidzianej mapy / 100.
- Dla $N$ obrazów, $y_i$ – liczba referencyjna, $\hat y_i$ – predykcja:

$$\mathrm{MAE} = \frac{1}{N}\sum_{i=1}^{N} |\hat y_i - y_i|, \qquad
\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (\hat y_i - y_i)^2}, \qquad
\bar e = \frac{1}{N}\sum_{i=1}^{N} (\hat y_i - y_i)$$

- $\bar e$ (średni błąd ze znakiem): < 0 oznacza systematyczne zaniżanie, > 0 zawyżanie. Miara pomocnicza.
- Metryki liczone łącznie, dla każdej domeny i dla każdej grupy liczby kłosów (sekcja 2.1).
- Zbiór testowy wymaga jawnej flagi `--allow-test` (zabezpieczenie przed wybieraniem modelu na teście).
- Wyniki: `predictions_<split>.csv` (per obraz), `metrics_<split>.csv` (łącznie / domeny / grupy),
  `count_groups.json` (progi grup).

`evaluate.py`:

```python
def count_group_edges(data_zip: Path, n_groups: int) -> list[float]:
    """Progi grup = kwantyle liczby kłosów w zbiorze uczącym (n_groups - 1 progów)."""
    counts = load_split(data_zip, "train")["count"].to_numpy()
    return np.quantile(counts, np.linspace(0, 1, n_groups + 1)[1:-1]).tolist()


def group_labels(edges: list[float]) -> list[str]:
    """Czytelne etykiety przedziałów, np. ``['<=35', '35-52', '>52']`` (lewy koniec otwarty)."""
    fmt = [f"{e:g}" for e in edges]
    middle = [f"{a}-{b}" for a, b in zip(fmt, fmt[1:])]
    return [f"<={fmt[0]}", *middle, f">{fmt[-1]}"]


def summarize(rows: list[dict], scope: str, key: str | None, order: list[str] | None = None) -> list[dict]:
    """Metryki dla wszystkich obrazów (``key=None``) albo osobno dla każdej wartości ``key``.

    ``order`` - kolejność wierszy (np. grupy od najmniejszej liczby kłosów); domyślnie alfabetyczna.
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault("all" if key is None else str(r[key]), []).append(r)
    out = []
    for name in [n for n in order if n in groups] if order else sorted(groups):
        g = groups[name]
        m = count_metrics([r["pred_count"] for r in g], [r["true_count"] for r in g])
        out.append({"scope": scope, "name": name, "n_images": len(g), "mae": m["mae"], "rmse": m["rmse"],
                    "mean_error": float(np.mean([r["error"] for r in g])),
                    "mean_true_count": float(np.mean([r["true_count"] for r in g]))})
    return out
```

### 3.6 Środowisko

- Lokalnie: Windows 10, Python 3.12, PyTorch 2.14.1+cu126, GTX 1050 Ti (4 GB) – tylko testy kodu
  i ewaluacja (ok. 24 min na 1476 obrazów; wąskim gardłem jest CPU: dekodowanie PNG z ZIP-a).
- Trening: Google Colab, GPU NVIDIA Tesla T4 (16 GB); notebook `notebooks/colab_train.ipynb`
  (kod z GitHuba, dane z Zenodo z kontrolą MD5, wyniki na Dysku Google, automatyczne wznawianie,
  zapis skrótu commita do `git_commit.txt`).
- Klaster PLGrid (Athena): afiliacja aktywna od 2026-11-09, grant w trakcie przyznawania;
  do tej pory wszystkie treningi wykonano w Colabie (1–2 treningi dziennie).

### 3.7 Sprawdzenia poprawności kodu (przed treningami)

- Mapy gęstości: suma mapy = liczba kłosów dla wszystkich wariantów (stała σ, jądro z ramek,
  po skalowaniu, odbiciu i obrocie).
- Augmentacje: `crop_only` i `thesis_aug` dają bajtowo te same dane co kod sprzed dodania nowych
  profili (te same ziarna); test zgodności położenia: po przekształceniu maksimum mapy leży na
  przekształconym kłosie (odsetek trafień dla stałej σ 93,2% / 87,8%, przy kontroli z celowo złym
  obrotem 15,4%; dla jądra z ramek 64,8% / 66,4% wobec 14,1% w kontroli);
- σ anizotropowa: zweryfikowane wymiary i wariancje jądra;
- harmonogram cosinusowy: po wznowieniu identyczna sekwencja lr jak bez przerwy;
- wznawianie treningu: historia po wznowieniu identyczna jak bez przerwy (test na danych);
- `evaluate.py`: predykcje identyczne z zapisanymi w trakcie treningu (różnica 0,0);
- przed pełnymi treningami: krótki trening testowy (32 obrazy, 40 epok) i test przeuczenia jednej
  porcji danych – tylko test kodu, **nie wynik**.
- Szybkość wczytywania próbek: crop_only 60 ms, geom_scale 68 ms, box 61 ms, wycinek 384 65 ms.

---

## 4. Plan eksperymentów i uzasadnienia

### 4.1 Zasada: jedna zmiana naraz

Jeden trening trwa ok. 6,3–6,5 h na T4 (1–2 dziennie), więc pełna siatka wariantów (augmentacja ×
wycinek × jądro × lr) była niemożliwa. Przyjęto schemat:
1. punkt odniesienia `crop_only` (sam losowy wycinek 256, stała σ = 10, stały lr);
2. warianty różniące się od niego **dokładnie jednym ustawieniem** (sprawdzone porównaniem plików
   konfiguracyjnych);
3. połączenie zmian, które pomogły;
4. powtórzenie najlepszego wariantu i punktu odniesienia z 2 dodatkowymi ziarnami (seed 43, 44).

### 4.2 Kryteria wyboru (tylko walidacja)

- **najlepsze val MAE** (minimum po 30 ocenach) – checkpoint `best.pt`;
- **średnia ± odchylenie MAE z 5 ostatnich ocen** (epoki 52–60) – mniej zależna od „szczęśliwej”
  epoki, bo walidacyjne MAE pojedynczego treningu waha się między ocenami o ±0,5–1 kłos
  (`summarize_runs.py`).

### 4.3 Warianty i dlaczego

| wariant (konfiguracja) | zmiana względem crop_only | hipoteza / uzasadnienie |
|---|---|---|
| `thesis_aug` | odbicie poziome + jasność i kontrast ±15% | profil zaplanowany w szkicu pracy; typowe augmentacje (przegląd: Shorten i Khoshgoftaar, J. Big Data 2019) |
| `cosine` | harmonogram lr cosinusowy | walidacja przy stałym lr mocno skacze; zmniejszanie lr pod koniec zwykle stabilizuje wynik (SGDR) |
| `geom_scale` | skala ×0,6–1,4 + odbicie + obrót o 90° | po crop_only/thesis_aug widać nasycenie przy ok. 105 kłosach i zaniżanie gęstych obrazów; domeny GWHD różnią się skalą (mediany rozmiaru kłosa 52–120 px w train, stosunek 2,3; zakres 1,4/0,6 ≈ 2,3, wyznaczony z danych uczących, nie z testu); pomniejszenie tworzy wycinki z większą liczbą kłosów; zdjęcia robione z góry, więc każda orientacja jest realistyczna |
| `box_kernel` | jądro anizotropowe z ramek (σ = 0,25·bok) | kłosy różnej wielkości i „leżące na boku”: 38% ramek ma stosunek boków > 1,5, a 16% > 2; idea jądra dopasowanego do obiektu: geometry-adaptive kernel (Zhang i in., MCNN, CVPR 2016; CSRNet); ograniczenie: ramki są równoległe do osi obrazu, więc kłos ukośny nie dostaje ukośnej plamki |
| `crop384` | wycinek 384 zamiast 256 | więcej kontekstu w gęstych łanach (512 odłożone: ok. 3–4× dłuższy trening) |
| `geom_scale_cosine` | połączenie geom_scale + cosine | geom_scale jako jedyny wyraźnie poprawił wynik, cosine ustabilizował trening |
| `*_seed43`, `*_seed44` | inne ziarno losowości (crop_only i geom_scale_cosine) | ocena rozrzutu wyników między treningami |

Odłożone (do ewentualnego późniejszego dodania): wycinek 512; stała σ = 5 lub 15 zamiast 10.
Po wynikach `crop384` i `box_kernel` nie ma przesłanek, żeby je uruchamiać.

### 4.4 Wszystkie wykonane treningi

Wspólne dla wszystkich: σ (gdy jądro stałe) = 10 px, downsample 8, density_scale 100, batch 4,
Adam lr 1·10⁻⁵, weight decay 0, 60 epok, walidacja co 2 epoki, cały zbiór uczący (3657) i walidacyjny (1476),
GPU T4 w Colabie. Czas: mediana czasu epoki bez walidacji / z walidacją.

| run | augmentacja | jądro | sigma [px] | wycinek | lr | seed | epoki | commit | min/epokę (bez/z walidacją) |
|---|---|---|---|---|---|---|---|---|---|
| crop_only | crop_only | fixed | 10.0 | 256 | constant | 42 | 60 | 726529d | 3,2 / 9,4 |
| thesis_aug | thesis_aug | fixed | 10.0 | 256 | constant | 42 | 60 | 726529d | 3,2 / 9,4 |
| geom_scale | geom_scale | fixed | 10.0 | 256 | constant | 42 | 60 | 212e166 | 3,4 / 9,7 |
| cosine | crop_only | fixed | 10.0 | 256 | cosine | 42 | 60 | 212e166 | 3,3 / 9,7 |
| box_kernel | crop_only | box | 0,25·bok ramki | 256 | constant | 42 | 60 | 212e166 | 3,2 / 10,1 |
| crop384 | crop_only | fixed | 10.0 | 384 | constant | 42 | 60 | 212e166 | 5,5 / 12,1 |
| geom_scale_cosine | geom_scale | fixed | 10.0 | 256 | cosine | 42 | 60 | 6913eda | 3,3 / 9,6 |
| crop_only_seed43 | crop_only | fixed | 10.0 | 256 | constant | 43 | 60 | 96913aa | 3,2 / 9,3 |
| crop_only_seed44 | crop_only | fixed | 10.0 | 256 | constant | 44 | 60 | 96913aa | 3,3 / 9,7 |
| geom_scale_cosine_seed43 | geom_scale | fixed | 10.0 | 256 | cosine | 43 | 60 | 96913aa | 3,4 / 9,7 |
| geom_scale_cosine_seed44 | geom_scale | fixed | 10.0 | 256 | cosine | 44 | 60 | 96913aa | 3,7 / 10,9 |

Konfiguracje: `configs/colab_csrnet_*.yaml`. Każdy katalog wyników zawiera `config.yaml`, `history.csv`,
`best.pt`, `last.pt`, `git_commit.txt` i `eval_validation/`.

---

## 5. Przebieg treningu – przykłady

### 5.1 crop_only (seed 42) – oceny walidacyjne

| epoka | lr | strata | val MAE | val RMSE |
|---|---|---|---|---|
| 2 | 1,00e-05 | 0.7817 | 5,46 | 10,45 |
| 4 | 1,00e-05 | 0.7048 | 6,63 | 11,72 |
| 6 | 1,00e-05 | 0.6604 | 9,14 | 14,66 |
| 8 | 1,00e-05 | 0.6375 | 6,73 | 12,39 |
| 10 | 1,00e-05 | 0.6285 | 5,64 | 11,72 |
| 12 | 1,00e-05 | 0.6244 | 4,91 | 10,58 |
| 14 | 1,00e-05 | 0.6138 | 6,55 | 12,56 |
| 16 | 1,00e-05 | 0.5926 | 4,66 | 10,36 |
| 18 | 1,00e-05 | 0.5762 | 4,44 | 9,92 |
| 20 | 1,00e-05 | 0.5737 | 4,89 | 11,20 |
| 22 | 1,00e-05 | 0.5707 | 5,10 | 9,95 |
| 24 | 1,00e-05 | 0.5615 | 5,00 | 10,67 |
| 26 | 1,00e-05 | 0.5582 | 5,42 | 11,29 |
| 28 | 1,00e-05 | 0.5580 | 5,49 | 11,07 |
| 30 | 1,00e-05 | 0.5501 | 7,02 | 12,16 |
| 32 | 1,00e-05 | 0.5343 | 4,25 | 9,06 |
| 34 | 1,00e-05 | 0.5544 | 4,19 | 9,54 |
| 36 | 1,00e-05 | 0.5440 | 4,35 | 9,26 |
| 38 | 1,00e-05 | 0.5529 | 4,40 | 9,25 |
| 40 | 1,00e-05 | 0.5335 | 5,17 | 10,99 |
| 42 | 1,00e-05 | 0.5338 | 5,24 | 10,61 |
| 44 | 1,00e-05 | 0.5169 | 5,34 | 10,86 |
| 46 | 1,00e-05 | 0.5230 | 4,49 | 9,73 |
| 48 | 1,00e-05 | 0.5250 | 4,66 | 8,66 |
| 50 | 1,00e-05 | 0.5198 | 4,23 | 9,53 |
| 52 | 1,00e-05 | 0.5261 | 6,10 | 9,29 |
| 54 | 1,00e-05 | 0.5226 | 4,43 | 9,59 |
| 56 | 1,00e-05 | 0.5074 | 4,05 | 9,29 |
| 58 | 1,00e-05 | 0.5156 | 4,78 | 10,59 |
| 60 | 1,00e-05 | 0.5082 | 3,77 | 8,10 |

### 5.2 geom_scale + cosine (seed 42) – oceny walidacyjne

| epoka | lr | strata | val MAE | val RMSE |
|---|---|---|---|---|
| 2 | 9.99e-06 | 0.8982 | 8,80 | 11,90 |
| 4 | 9.94e-06 | 0.8092 | 6,73 | 10,12 |
| 6 | 9.83e-06 | 0.7538 | 12,92 | 16,04 |
| 8 | 9.67e-06 | 0.7386 | 4,14 | 6,88 |
| 10 | 9.46e-06 | 0.7147 | 8,38 | 11,27 |
| 12 | 9.19e-06 | 0.7153 | 5,98 | 8,97 |
| 14 | 8.89e-06 | 0.6916 | 12,14 | 14,99 |
| 16 | 8.54e-06 | 0.6753 | 3,90 | 6,74 |
| 18 | 8.15e-06 | 0.6801 | 4,44 | 6,77 |
| 20 | 7.72e-06 | 0.6665 | 4,76 | 7,18 |
| 22 | 7.27e-06 | 0.6581 | 4,96 | 6,85 |
| 24 | 6.79e-06 | 0.6628 | 4,31 | 6,90 |
| 26 | 6.29e-06 | 0.6428 | 4,28 | 6,15 |
| 28 | 5.78e-06 | 0.6575 | 4,32 | 6,60 |
| 30 | 5.26e-06 | 0.6403 | 6,36 | 8,91 |
| 32 | 4.74e-06 | 0.6440 | 3,99 | 6,83 |
| 34 | 4.22e-06 | 0.6547 | 4,04 | 6,58 |
| 36 | 3.71e-06 | 0.6502 | 4,37 | 6,36 |
| 38 | 3.21e-06 | 0.6186 | 3,59 | 6,15 |
| 40 | 2.73e-06 | 0.6309 | 3,27 | 5,64 |
| 42 | 2.28e-06 | 0.6211 | 5,23 | 7,69 |
| 44 | 1.85e-06 | 0.6219 | 3,40 | 5,69 |
| 46 | 1.46e-06 | 0.6272 | 3,32 | 5,47 |
| 48 | 1.11e-06 | 0.6336 | 3,37 | 5,35 |
| 50 | 8.07e-07 | 0.6340 | 3,94 | 6,16 |
| 52 | 5.45e-07 | 0.6214 | 3,75 | 5,98 |
| 54 | 3.32e-07 | 0.6108 | 3,76 | 5,94 |
| 56 | 1.70e-07 | 0.6131 | 3,48 | 5,58 |
| 58 | 6.16e-08 | 0.6064 | 3,58 | 5,69 |
| 60 | 6.85e-09 | 0.6259 | 3,64 | 5,76 |

Widać różnicę zachowania: przy stałym lr walidacyjne MAE skacze do końca treningu (w 5 ostatnich
ocenach od 3,77 do 6,10), przy cosinusowym lr wynik w ostatnich epokach jest prawie stały (3,48–3,76).

---

## 6. Wyniki CSRNet (zbiór walidacyjny, 1476 obrazów)

Wszystkie liczby z oceny `best.pt` skryptem `evaluate.py` na pełnym zbiorze walidacyjnym
(oprócz kolumn „5 ostatnich ocen”, które pochodzą z `history.csv`).

### 6.1 Zestawienie główne

| run | najlepsza epoka | MAE | RMSE | średni błąd | MAE 5 ostatnich ocen (śr. ± odch.) | RMSE 5 ostatnich (śr.) | MAE bez UQ_5 | maks. przewidziana liczba |
|---|---|---|---|---|---|---|---|---|
| crop_only | 60 | 3,77 | 8,10 | -1,08 | 4,62 ± 0,91 | 9,37 | 2,93 | 108,7 |
| thesis_aug | 58 | 3,91 | 8,47 | -3,01 | 4,31 ± 0,31 | 9,26 | 3,06 | 107,1 |
| geom_scale | 48 | 3,13 | 5,33 | -0,12 | 4,19 ± 0,85 | 6,69 | 2,87 | 143,7 |
| cosine | 54 | 4,19 | 8,88 | -1,33 | 4,25 ± 0,04 | 9,17 | 3,26 | 102,9 |
| box_kernel | 60 | 4,26 | 8,48 | -0,32 | 5,22 ± 0,99 | 9,71 | 3,42 | 104,3 |
| crop384 | 22 | 3,94 | 8,30 | -1,12 | 4,84 ± 0,90 | 9,89 | 3,09 | 106,8 |
| geom_scale_cosine | 40 | 3,27 | 5,64 | -0,19 | 3,64 ± 0,12 | 5,79 | 2,96 | 137,4 |
| crop_only_seed43 | 58 | 3,99 | 9,31 | -2,54 | 4,89 ± 1,06 | 9,82 | 3,00 | 95,5 |
| crop_only_seed44 | 54 | 3,80 | 7,84 | -1,04 | 4,41 ± 0,75 | 9,10 | 3,01 | 112,0 |
| geom_scale_cosine_seed43 | 46 | 3,23 | 5,51 | -0,80 | 3,60 ± 0,12 | 5,94 | 2,98 | 142,7 |
| geom_scale_cosine_seed44 | 48 | 3,34 | 5,36 | -0,35 | 3,69 ± 0,20 | 5,96 | 3,16 | 148,7 |

„Maks. przewidziana liczba” – największa przewidziana liczba kłosów na jednym obrazie walidacyjnym
(prawdziwe maksimum to 179).

### 6.2 Grupy liczby kłosów

MAE / RMSE / średni błąd w każdej grupie:

| run | ≤34 (n=1156): MAE / RMSE / śr. błąd | 34–54 (n=266) | >54 (n=54) |
|---|---|---|---|
| crop_only | 2,53 / 3,57 / 0,57 | 3,94 / 5,92 / -2,58 | 29,46 / 36,70 / -29,05 |
| thesis_aug | 2,26 / 3,24 / -1,21 | 5,39 / 7,71 / -4,97 | 32,00 / 37,97 / -32,00 |
| geom_scale | 2,54 / 3,79 / 0,82 | 3,81 / 6,50 / -1,92 | 12,26 / 16,14 / -11,26 |
| cosine | 2,69 / 3,62 / 0,65 | 4,63 / 6,64 / -3,29 | 34,04 / 40,69 / -34,04 |
| box_kernel | 3,02 / 3,99 / 1,41 | 4,57 / 6,85 / -2,03 | 29,24 / 37,33 / -28,80 |
| crop384 | 2,63 / 3,63 / 0,65 | 4,29 / 6,25 / -2,90 | 30,30 / 37,51 / -30,24 |
| geom_scale_cosine | 2,63 / 3,89 / 0,72 | 4,04 / 6,79 / -1,77 | 13,20 / 17,84 / -11,73 |
| crop_only_seed43 | 2,32 / 3,41 / -0,60 | 4,86 / 7,05 / -4,28 | 35,50 / 43,32 / -35,50 |
| crop_only_seed44 | 2,57 / 3,54 / 0,63 | 4,20 / 6,24 / -2,78 | 28,24 / 34,95 / -28,18 |
| geom_scale_cosine_seed43 | 2,57 / 3,93 / -0,03 | 4,40 / 7,07 / -2,45 | 11,61 / 15,91 / -9,19 |
| geom_scale_cosine_seed44 | 2,84 / 4,20 / 0,33 | 4,20 / 6,71 / -2,02 | 9,72 / 13,62 / -6,82 |

### 6.3 Domeny (MAE)

W nagłówku: liczba obrazów i średnia prawdziwa liczba kłosów na obraz w domenie.

| run | NAU_1 (n=20, śr. 62,0) | UQ_1 (n=22, śr. 29,1) | UQ_2 (n=16, śr. 2,4) | UQ_3 (n=14, śr. 21,2) | UQ_4 (n=30, śr. 34,6) | UQ_5 (n=30, śr. 122,7) | UQ_6 (n=30, śr. 38,2) | Usask_1 (n=200, śr. 29,9) | Utokyo_1 (n=538, śr. 26,4) | Utokyo_2 (n=456, śr. 28,5) | Utokyo_3 (n=120, śr. 25,7) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| crop_only | 7,03 | 7,73 | 1,45 | 4,53 | 5,29 | 44,19 | 4,65 | 3,16 | 2,02 | 2,28 | 6,55 |
| thesis_aug | 12,25 | 10,76 | 0,41 | 5,56 | 7,69 | 44,84 | 6,54 | 3,44 | 2,15 | 1,72 | 6,71 |
| geom_scale | 5,91 | 7,15 | 2,33 | 2,91 | 4,71 | 15,43 | 4,28 | 3,88 | 1,78 | 2,07 | 7,08 |
| cosine | 11,32 | 10,33 | 1,21 | 5,89 | 5,89 | 48,83 | 6,50 | 3,19 | 2,14 | 2,71 | 6,35 |
| box_kernel | 5,69 | 8,62 | 1,56 | 4,53 | 5,23 | 44,65 | 3,89 | 3,16 | 2,31 | 3,25 | 7,70 |
| crop384 | 7,13 | 9,91 | 0,75 | 5,10 | 5,27 | 45,11 | 5,48 | 2,96 | 2,09 | 2,72 | 6,18 |
| geom_scale_cosine | 4,45 | 7,34 | 1,23 | 2,58 | 4,39 | 18,28 | 2,96 | 3,88 | 1,90 | 2,26 | 7,68 |
| crop_only_seed43 | 11,08 | 10,78 | 0,70 | 5,20 | 5,78 | 51,77 | 6,17 | 2,99 | 1,95 | 2,05 | 7,15 |
| crop_only_seed44 | 7,78 | 8,80 | 0,76 | 4,61 | 5,52 | 41,60 | 4,49 | 3,04 | 1,95 | 2,57 | 6,69 |
| geom_scale_cosine_seed43 | 4,81 | 7,36 | 0,97 | 2,58 | 4,80 | 15,23 | 2,96 | 4,17 | 2,15 | 1,93 | 7,50 |
| geom_scale_cosine_seed44 | 4,67 | 6,93 | 1,94 | 2,72 | 4,50 | 12,04 | 3,51 | 4,29 | 2,23 | 2,30 | 7,49 |

### 6.4 Wnioski z serii „jedna zmiana naraz”

1. **Augmentacja skali (`geom_scale`) to jedyna zmiana, która wyraźnie poprawiła wynik.**
   - MAE 3,77 → 3,13, RMSE 8,10 → 5,33.
   - Zysk pochodzi prawie w całości z obrazów gęstych: grupa > 54 kłosy 29,5 → 12,3; domena UQ_5
     (średnio 123 kłosy na obraz) 44,2 → 15,4. Bez UQ_5 MAE prawie się nie zmienia (2,93 → 2,87).
   - Usunięte **nasycenie**: wszystkie modele bez augmentacji skali przewidują najwyżej ok. 96–112 kłosów
     na obraz (także gdy prawdziwa liczba to 130–179); geom_scale dochodzi do 144.
   - Średni błąd ze znakiem prawie zerowy (−0,12 vs −1,08).
   - Słabsze strony: Utokyo_3 gorzej (7,1 vs 6,6), Usask_1 lekkie zawyżanie (3,9 vs 3,2),
     walidacja w kolejnych ocenach mocno się waha (± 0,85).
2. **Problem gęstych obrazów to skala kłosów, a nie inne czynniki:** większy wycinek (kontekst),
   jądro z ramek (kształt mapy) ani harmonogram lr nie zmieniły zaniżania w grupie > 54 (29–34 MAE).
3. **Cosinusowy lr nie poprawia dokładności (4,19 vs 3,77), ale stabilizuje końcówkę treningu**
   (MAE 5 ostatnich ocen 4,25 ± 0,04 vs 4,62 ± 0,91). Pierwsze oceny cosine i crop_only były niemal
   identyczne (5,44 vs 5,46), co potwierdza powtarzalność kodu przy tym samym ziarnie.
4. **`thesis_aug` (jasność/kontrast + odbicie)** – najlepsze MAE nieco gorsze (3,91), ale stabilniejsza
   końcówka (4,31 ± 0,31); najsilniejsze zaniżanie (średni błąd −3,01), bardzo słabo na NAU_1 i UQ_1.
5. **`box_kernel` nie pomógł** (4,26; końcówka 5,22 ± 0,99), choć ma mały średni błąd (−0,32) i jest
   lepszy na NAU_1 i UQ_6; gorszy na Utokyo_2/3 i na obrazach rzadkich (zawyżanie +1,41 w grupie ≤ 34).
6. **`crop384` nie pomógł** (3,94; najlepszy wynik już w epoce 22, potem tylko wahania).
7. **Połączenie `geom_scale` + `cosine`:** najlepsze MAE 3,27 (≈ geom_scale; różnica 0,14 to szum),
   ale wyraźnie najlepsza i najstabilniejsza końcówka: 3,64 ± 0,12 (geom_scale: 4,19 ± 0,85),
   RMSE z 5 ostatnich ocen 5,79. Efekt augmentacji skali na obrazach gęstych powtórzył się
   (> 54: 13,2; UQ_5: 18,3). Lepsze niż geom_scale na NAU_1, UQ_3, UQ_6 (małe domeny, 14–30 obrazów).

### 6.5 Najgorsze przypadki najlepszego modelu (geom_scale + cosine, seed 42)

| domena | prawdziwa liczba | przewidziana | błąd |
|---|---|---|---|
| UQ_5 | 165 | 122,2 | -42,8 |
| UQ_5 | 179 | 137,4 | -41,6 |
| UQ_5 | 168 | 127,3 | -40,7 |
| Utokyo_3 | 47 | 6,3 | -40,7 |
| Utokyo_3 | 54 | 14,2 | -39,8 |
| UQ_5 | 138 | 100,1 | -37,9 |
| UQ_5 | 132 | 95,3 | -36,7 |
| UQ_5 | 126 | 90,7 | -35,3 |
| Utokyo_3 | 43 | 8,6 | -34,4 |
| Utokyo_3 | 57 | 23,3 | -33,7 |
| Utokyo_3 | 31 | 64,1 | 33,1 |
| Utokyo_3 | 35 | 2,7 | -32,3 |

- **UQ_5:** najgęstsze obrazy (126–179 kłosów) nadal są zaniżane o 35–43 kłosy – nasycenie mniejsze,
  ale nie zniknęło.
- **Utokyo_3:** skrajne zaniżanie (np. 47 → 6, 35 → 3) i pojedyncze zawyżenie (31 → 64). Utokyo_3
  ma MAE 6–8 we **wszystkich** 11 modelach, więc problem leży raczej w samych obrazach tej domeny
  (faza rozwoju „multiple”, NARO-Hokkaido) niż w ustawieniach treningu. Kandydat do rysunku
  z najgorszymi przypadkami (planowany).

### 6.6 Powtarzalność: 3 ziarna losowości

Ziarno (seed) zmienia losową inicjalizację części wag (backend), położenia wycinków, augmentacje
i kolejność obrazów. Dane i podział są te same.

| miara | crop_only seed 42 / 43 / 44 | średnia ± odch. | geom_scale+cosine seed 42 / 43 / 44 | średnia ± odch. |
|---|---|---|---|---|
| MAE | 3,77 / 3,99 / 3,80 | **3,85 ± 0,12** | 3,27 / 3,23 / 3,34 | **3,28 ± 0,05** |
| RMSE | 8,10 / 9,31 / 7,84 | **8,42 ± 0,78** | 5,64 / 5,51 / 5,36 | **5,50 ± 0,14** |
| średni błąd | -1,08 / -2,54 / -1,04 | **-1,55 ± 0,85** | -0,19 / -0,80 / -0,35 | **-0,45 ± 0,32** |
| MAE ≤34 | 2,53 / 2,32 / 2,57 | **2,47 ± 0,13** | 2,63 / 2,57 / 2,84 | **2,68 ± 0,14** |
| MAE 34–54 | 3,94 / 4,86 / 4,20 | **4,33 ± 0,48** | 4,04 / 4,40 / 4,20 | **4,22 ± 0,18** |
| MAE >54 | 29,46 / 35,50 / 28,24 | **31,06 ± 3,89** | 13,20 / 11,61 / 9,72 | **11,51 ± 1,74** |
| UQ_5 | 44,19 / 51,77 / 41,60 | **45,86 ± 5,28** | 18,28 / 15,23 / 12,04 | **15,18 ± 3,12** |
| NAU_1 | 7,03 / 11,08 / 7,78 | **8,63 ± 2,16** | 4,45 / 4,81 / 4,67 | **4,64 ± 0,18** |
| Usask_1 | 3,16 / 2,99 / 3,04 | **3,06 ± 0,09** | 3,88 / 4,17 / 4,29 | **4,11 ± 0,21** |
| Utokyo_3 | 6,55 / 7,15 / 6,69 | **6,80 ± 0,31** | 7,68 / 7,50 / 7,49 | **7,56 ± 0,10** |
| MAE 5 ostatnich ocen | 4,62 / 4,89 / 4,41 | **4,64 ± 0,24** | 3,64 / 3,60 / 3,69 | **3,65 ± 0,05** |
| maks. przewidziana liczba | 108,67 / 95,52 / 112,03 | **105,41 ± 8,72** | 137,40 / 142,73 / 148,68 | **142,94 ± 5,65** |

Wnioski:
1. **Przewaga geom_scale + cosine nad crop_only jest systematyczna:** każdy z 3 treningów najlepszego
   wariantu ma niższe MAE niż każdy z 3 treningów crop_only. Różnica MAE 0,57 jest kilka razy większa
   od rozrzutu między ziarnami; RMSE 8,42 → 5,50.
2. **Najlepszy wariant jest bardziej powtarzalny:** rozrzut MAE ± 0,05 vs ± 0,12, RMSE ± 0,14 vs ± 0,78.
   Nasycenie crop_only (maks. predykcja 96–112) wystąpiło we wszystkich 3 treningach – to cecha
   wariantu, nie przypadek.
3. **Kompromis:** najlepszy wariant ma mniejszy błąd tylko na ok. połowie obrazów
   (52,0 / 48,4 / 51,0% w kolejnych ziarnach). Zysk jest skupiony na obrazach gęstych (> 54: 31,1 → 11,5;
   UQ_5: 45,9 → 15,2; NAU_1: 8,6 → 4,6), a na kilku grupach jest niewielki, ale powtarzalny koszt:
   grupa ≤ 34 (2,47 → 2,68), Usask_1 (3,06 → 4,11), Utokyo_3 (6,80 → 7,56). Prawdopodobne wyjaśnienie
   (niesprawdzone): augmentacja skali uczy, że kłosy mogą mieć różny rozmiar, więc na rzadkich
   obrazach model częściej liczy fragmenty niebędące kłosami.
4. Na walidacji przeważają obrazy rzadkie (78%), a mimo to bilans jest wyraźnie na plus. W teście
   obrazów gęstych jest 38% (walidacja: 4%) – można oczekiwać, że różnica będzie tam lepiej widoczna,
   ale to zostanie sprawdzone dopiero jednorazowo na teście.

### 6.7 Wybór modelu CSRNet do porównania z YOLO

**geom_scale + cosine** – najlepszy według obu kryteriów walidacyjnych (najlepsze MAE ≈ najlepsze
z całej serii; najlepsza średnia z 5 ostatnich ocen) i najbardziej powtarzalny. Do testu: 3 modele
(seed 42, 43, 44), wynik jako średnia ± odchylenie. Otwarta kwestia: ocena `best.pt` (najlepsza epoka)
czy `last.pt` (ostatnia) – przy cosinusowym lr różnica jest mała, bo końcówka jest stabilna.

---

## 7. Ograniczenia i zagrożenia dla wniosków (do dyskusji)

- Jeden podział danych; walidacja niezbalansowana względem liczby kłosów (sekcja 2.1) i pochodząca
  z innych kontynentów niż trening.
- Większość wariantów trenowana z jednym ziarnem; różnice < 0,5 MAE między nimi są niepewne.
- σ = 10 px przyjęta, a nie dobrana; wariant z jądrem z ramek nie pomógł, stałych σ 5/15 nie testowano.
- Kłos reprezentowany przez środek ramki osiowej; ramki nie opisują orientacji ukośnej.
- Liczba referencyjna = liczba ramek; błędy adnotacji w GWHD przenoszą się na wyniki.
- Domeny różnią się skalą (GSD 0,2–0,4 mm/px), więc liczba kłosów na obraz nie jest gęstością
  na powierzchnię.
- Obrazy JPEG/PNG: test w 82% z JPEG, train w 11%, walidacja 0% – różnica kompresji między podziałami.
- Ograniczony budżet obliczeniowy (Colab T4): 60 epok, batch 4, brak przeszukiwania hiperparametrów.

---

## 8. Rysunki (`make_figures.py`, PDF + PNG w `outputs/figures/`)

| plik | treść |
|---|---|
| `dane_domeny` | liczba obrazów i kłosów w domenach |
| `dane_rozklad_liczby_klosow` | rozkład liczby kłosów na obraz w podziałach |
| `dane_grupy_liczby_klosow` (+ .csv) | udział grup ≤34 / 35–54 / >54 w podziałach |
| `dane_rozmiar_klosow` | rozkład rozmiarów ramek |
| `dane_przyklad_mapy_gestosci` | obraz z ramkami i odpowiadająca mu mapa gęstości |
| `dane_augmentacja` | przykładowe wycinki bez i z augmentacją (mapa jako nakładka) |
| `wyniki_krzywe_uczenia` | val MAE w kolejnych epokach dla wybranych treningów; pierścień = najlepsza epoka, wartość w legendzie |
| `wyniki_rozrzut_validation` | prawdziwa vs przewidziana liczba kłosów (punkt = obraz), panel na trening |
| `wyniki_mae_grupy_validation` | MAE w grupach liczby kłosów |
| `wyniki_krzywe_uczenia_csrnet`, `wyniki_rozrzut_validation_csrnet`, `wyniki_mae_grupy_validation_csrnet` | jw. dla crop_only, cosine i geom_scale + cosine (seed 42); na rozrzucie dobrze widać nasycenie crop_only i cosine przy ok. 100 kłosach i jego brak w geom_scale + cosine; na krzywych – stabilizację końcówki przy lr cosinusowym |
| `wyniki_ablacja` | seria „jedna zmiana naraz”: (a) MAE łącznie – najlepszy checkpoint i średnia ± odch. z 5 ostatnich ocen, (b) MAE w grupie > 54 kłosów |
| `wyniki_seedy_grupy` | crop_only vs geom_scale + cosine, średnia ± odch. z 3 seedów (kropki = pojedyncze treningi): łącznie i w 3 grupach liczby kłosów (osobne skale osi) |
| `wyniki_seedy_domeny` | jw. dla 11 domen walidacji (oś logarytmiczna, domeny według średniej liczby kłosów) |
| `wyniki_najgorsze_przypadki` | geom_scale + cosine (seed 42): 3 największe zaniżenia (2 × UQ_5, Utokyo_3) i największe zawyżenie (Utokyo_3); u góry zdjęcie z ramkami z adnotacji, u dołu przewidziana mapa gęstości |

Pliki z dopiskiem `_smoke` to tylko test skryptu (nie do pracy). Pliki bez dopisku `_csrnet`
(`wyniki_krzywe_uczenia`, `wyniki_rozrzut_validation`, `wyniki_mae_grupy_validation`) pochodzą z pierwszych
dwóch treningów (crop_only, thesis_aug). Polecenia: `python make_figures.py summary` (zestawienia, seedy,
najgorsze przypadki) i `python make_figures.py run --run outputs/<run> ... --tag <dopisek>`.

Obserwacje z rysunku najgorszych przypadków (ocena wzrokowa, do sprawdzenia przy opisie):
- UQ_5: mapa ma plamki na większości kłosów, ale w najgęstszych skupiskach kłosy nachodzą na siebie
  i część nie dostaje osobnej plamki – zaniżenie o ok. 40 kłosów;
- Utokyo_3, 47 → 6: kłosy są zielone i słabo odróżniają się od liści (wczesna faza), model prawie ich
  nie widzi;
- Utokyo_3, 31 → 64: model zaznacza wiele kłosów, które na zdjęciu wyglądają na kłosy bez ramek
  w adnotacji – możliwe niepełne adnotacje tego obrazu (wymaga sprawdzenia, nie przesądzać).
  **Aktualizacja:** YOLO default liczy na tym obrazie 28 kłosów (prawie zgodnie z adnotacją), więc
  ta hipoteza jest mniej prawdopodobna (sekcja 9.7).

---

## 9. YOLO – metoda porównawcza (w trakcie)

Pełne uzasadnienie ze źródłami: `docs/yolo_wybor.md`. Stan (2026-11-18): **oba warianty wytrenowane
w Colabie i ocenione na walidacji** (sekcje 9.6–9.7); test jeszcze nieużyty.

### 9.1 Wybór modelu: YOLO26m (Ultralytics)

1. Jedyne znalezione porównanie na GWHD 2021 z **tym samym oficjalnym podziałem** (WheatHead-26M,
   przyjęte na IEEE WIECON-ECE 2026): YOLO26m najlepszy z YOLOv8n/s/m i YOLO26s/m (test: mAP@0,5
   0,762 vs 0,734 dla YOLOv8m; liczenie MAE 8,09 vs 8,92). Autorzy zastrzegają różne ustawienia
   treningu obu wersji.
2. Najnowsza wersja Ultralytics (styczeń 2026): przypisywanie etykiet STAL poprawiające małe obiekty,
   opcjonalna głowica bez NMS (istotne przy nachodzących kłosach), na COCO +1,6–2,8 AP względem YOLO11.
3. Rozmiar m: najlepszy w WheatHead-26M; l/x 1,3–2,8× droższe obliczeniowo.
4. Alternatywy: YOLOv8 (najczęściej cytowany w pracach rolniczych, m.in. jako odniesienie dla map
   gęstości w DMseg-Count), YOLO11.

### 9.2 Ustawienia

| ustawienie | wartość | uzasadnienie |
|---|---|---|
| wagi startowe | `yolo26m.pt` (COCO) | transfer, jak CSRNet z VGG-16 ImageNet |
| `imgsz` | 1024 | natywna rozdzielczość; 640 zmniejszyłoby kłosy o 37%; CSRNet też ocenia całe obrazy 1024 px |
| `epochs` / `patience` | 80 / 15 | jak w WheatHead-26M (ten sam zbiór i podział) |
| `cos_lr` | true | jak w WheatHead-26M; spójne z najlepszym CSRNet |
| `optimizer` | auto (AdamW albo MuSGD wg liczby iteracji) | domyślne Ultralytics |
| `batch` | 8 | pamięć T4 (zużycie 11,8 GB z ok. 15 GB) |
| `max_det` | 1000 | domyślne 300; najgęstsze obrazy mają > 150 kłosów, a do wyboru progu potrzebne są też detekcje o niskiej pewności |
| `seed` | 42, `deterministic: true` | jak CSRNet |

Czas na T4: ok. 7 min na epokę (5:47 trening, 1:19 walidacja na 1476 obrazach), czyli ok. 9,5 h
na 80 epok (mniej, jeśli zadziała wczesne zatrzymanie).

### 9.3 Augmentacje – dwa warianty różniące się tylko augmentacjami

| konfiguracja | augmentacje | rola |
|---|---|---|
| `yolo26m_default` | domyślne Ultralytics, wpisane jawnie: HSV (0,015 / 0,7 / 0,4), przesunięcie ±10%, skala ×0,5–1,5, odbicie poziome 0,5, mosaic 1,0 (wyłączany w ostatnich 10 epokach) | wariant główny – tak YOLO jest używane w literaturze o kłosach; każda metoda dostaje swój typowy przepis; zakres skali obejmuje ×0,6–1,4 z CSRNet |
| `yolo26m_geom` | jak najlepszy CSRNet: skala ×0,6–1,4, odbicia poziome i pionowe (zamiast obrotu o 90°, którego Ultralytics nie ma; dają 4 z 8 orientacji), przesunięcie ±10%, bez HSV i bez mosaic | kontrola: czy wniosek z porównania zależy od augmentacji detektora |

Do porównania z CSRNet wybierany jest wariant lepszy **na walidacji**. Uwaga: przy zainstalowanej
bibliotece albumentations Ultralytics dodaje rozmycie / skalę szarości / CLAHE z p = 0,01 (w obu
wariantach jednakowo).

### 9.4 Liczenie kłosów z detekcji i ocena

- Liczba kłosów = liczba detekcji z pewnością ≥ próg. Predykcje zapisywane są z progiem 0,001,
  a próg liczenia wybierany jest na **walidacji** (najmniejsze MAE w siatce 0,05–0,95, krok 0,01);
  na teście używany jest próg z walidacji. Dla porównania zapisywane jest też MAE przy domyślnym 0,25.
- Wyniki w **tym samym formacie, grupach i domenach co CSRNet** (te same pliki CSV, te same progi grup).
- mAP@0,5 i mAP@0,5:0,95 (walidator Ultralytics) – raportowane osobno od MAE/RMSE.
- YOLO uczy się na tych samych ramkach, co CSRNet (te same poprawki nazw i przycięcie do obrazu);
  sprawdzone na próbce: współrzędne ramek po konwersji zgodne co do 0,001 px.

`src/yolo_utils.py`:

```python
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
```

`train_yolo.py`:

```python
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
```

Fragment `evaluate_yolo.py` – wybór progu i liczenie:

`evaluate_yolo.py`:

```python
    # --- próg pewności ---
    if args.conf is not None:
        threshold, source = args.conf, "podany ręcznie (--conf)"
    elif args.threshold_from:
        threshold = json.loads(resolve(args.threshold_from).read_text(encoding="utf-8"))["threshold"]
        source = f"z oceny walidacyjnej: {args.threshold_from}"
    else:
        sweep = threshold_sweep(conf, true, THRESHOLDS)
        write_csv(out_dir / "threshold_sweep.csv", sweep, ["threshold", "mae", "rmse", "mean_error"])
        threshold, source = best_threshold(sweep), "najmniejsze MAE na zbiorze walidacyjnym (siatka 0,05-0,95)"
    ref = counts_at_threshold(conf, 0.25) - true  # dla porównania: domyślny próg predykcji Ultralytics
    (out_dir / "conf_threshold.json").write_text(json.dumps({
        "threshold": threshold, "source": source, "split": args.split, "weights": str(weights), "imgsz": imgsz,
        "iou": args.iou, "max_det": args.max_det, "mae_at_0.25": float(np.abs(ref).mean()),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Próg pewności: {threshold:.2f} ({source})")

    # --- liczba kłosów: te same pliki i metryki co CSRNet ---
    pred = counts_at_threshold(conf, threshold)
    rows = []
    for (idx, row), p in zip(df.iterrows(), pred):
        err = float(p) - float(row["count"])
        rows.append({"index": idx, "image_name": row["image_name"], "domain": row["domain"],
                     "true_count": float(row["count"]), "pred_count": float(p), "error": err, "abs_error": abs(err),
                     "group": labels[int(np.searchsorted(edges, row["count"], side="left"))]})
    metrics = summarize(rows, "all", None) + summarize(rows, "domain", "domain") + summarize(rows, "group", "group", labels)
    write_csv(out_dir / f"predictions_{args.split}.csv", rows, PRED_FIELDS)
    write_csv(out_dir / f"metrics_{args.split}.csv", metrics, METRIC_FIELDS)
    (out_dir / "count_groups.json").write_text(json.dumps({
        "edges": edges, "labels": labels, "rule": "prog[g-1] < true_count <= prog[g]",
        "source": "kwantyle liczby kłosów w całym zbiorze uczącym", "n_groups": args.n_groups,
        "checkpoint": str(weights), "split": args.split,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    for m in metrics:
        print(f"{m['scope']:>6} | {m['name']:<14} | n={m['n_images']:5d} | MAE {m['mae']:7.2f} | "
              f"RMSE {m['rmse']:7.2f} | śr. błąd {m['mean_error']:+7.2f}")
```

Konfiguracja wariantu głównego:

`configs/colab_yolo26m_default.yaml`:

```yaml
# Trening YOLO26m (Ultralytics) w Google Colab: augmentacje DOMYŚLNE Ultralytics (wariant główny).
# Para colab_yolo26m_default / colab_yolo26m_geom różni się WYŁĄCZNIE sekcją augmentation (i run_name).
# Uzasadnienie wyboru modelu i ustawień oraz źródła: docs/yolo_wybor.md.
# Uruchamiany z notebooks/colab_train_yolo.ipynb (CONFIG = "configs/colab_yolo26m_default.yaml").

run_name: yolo26m_default
seed: 42
model: yolo26m.pt            # wagi wstępnie wytrenowane na COCO (Ultralytics pobiera je w Colabie)

data_zip: /content/data/gwhd_2021.zip
yolo_data_dir: /content/yolo_data   # wynik prepare_yolo.py (lokalny dysk Colaba)
output_dir: /content/drive/MyDrive/counting-crops/outputs

# Trening
imgsz: 1024                  # natywna rozdzielczość GWHD 2021 (bez zmniejszania małych kłosów)
epochs: 80
patience: 15                 # wczesne zatrzymanie po 15 epokach bez poprawy fitness na walidacji
batch: 8                     # przy "CUDA out of memory" zmień na 4 PRZED startem treningu
workers: 2                   # Colab ma 2 rdzenie CPU
optimizer: auto              # Ultralytics wybiera AdamW albo MuSGD zależnie od liczby iteracji
cos_lr: true                 # harmonogram cosinusowy (jak w najlepszym wariancie CSRNet)
deterministic: true
max_det: 1000                # najgęstsze obrazy GWHD mają ponad 150 kłosów; domyślne 300 to za mało z zapasem
cache: false                 # 3657 obrazów 1024x1024 nie mieści się w RAM Colaba

# Augmentacje = wartości domyślne Ultralytics (docs.ultralytics.com/usage/cfg), wpisane jawnie,
# żeby wynik nie zależał od zmian domyślnych wartości w kolejnych wersjach biblioteki.
augmentation:
  hsv_h: 0.015               # zmiana odcienia
  hsv_s: 0.7                 # zmiana nasycenia
  hsv_v: 0.4                 # zmiana jasności
  degrees: 0.0
  translate: 0.1             # przesunięcie do ±10% (odpowiednik losowego położenia wycinka w CSRNet)
  scale: 0.5                 # skala x0,5-1,5 (obejmuje zakres x0,6-1,4 z geom_scale w CSRNet)
  shear: 0.0
  perspective: 0.0
  flipud: 0.0
  fliplr: 0.5                # odbicie poziome
  mosaic: 1.0                # łączenie 4 obrazów w jeden
  mixup: 0.0
  cutmix: 0.0
  close_mosaic: 10           # mosaic wyłączany w ostatnich 10 epokach
```

### 9.5 Uczciwość porównania (do opisania w metodzie)

- Te same obrazy uczące (3657), walidacyjne (1476) i testowe (1382) oraz te same adnotacje.
- Model i hiperparametry obu metod wybierane tylko na walidacji; próg pewności YOLO też na walidacji.
- Obie sieci startują z wag wstępnie wytrenowanych (VGG-16 ImageNet / YOLO26 COCO).
- Te same metryki liczenia i te same grupy / domeny; mAP tylko dla YOLO, osobno.
- Różnice, które trzeba uczciwie opisać: inna rozdzielczość wejścia w treningu (CSRNet: wycinki 256
  z obrazów 1024; YOLO: całe obrazy 1024), inne augmentacje (stąd dwa warianty YOLO), inny budżet
  epok (60 vs do 80) – każda metoda z typowym dla siebie przepisem treningowym.

### 9.6 Wyniki YOLO na walidacji (1476 obrazów)

Oba treningi: Ultralytics 8.4.215, torch 2.14.1+cu130, Tesla T4 (`versions.txt`). Ocena `best.pt`
(najlepsza epoka według fitness Ultralytics = 0,9·mAP50-95 + 0,1·mAP50) skryptem `evaluate_yolo.py`
w Colabie, zaraz po treningu.

| | yolo26m_default | yolo26m_geom |
|---|---|---|
| epoki (wczesne zatrzymanie, patience 15) / najlepsza epoka | 39 / 24 | 64 / 49 |
| czas treningu (T4) | 4,8 h | 6,4 h |
| próg pewności wybrany na walidacji | 0,22 | 0,19 |
| **MAE / RMSE** | **2,68** / 5,04 | **2,72** / 4,51 |
| MAE przy domyślnym progu 0,25 | 2,77 | 2,78 |
| średni błąd | −0,47 | +0,38 |
| MAE ≤ 34 / 35–54 / > 54 kłosy | 1,98 / 3,64 / 13,06 | 2,15 / 3,49 / 11,04 |
| średni błąd > 54 kłosy | −11,69 | −8,56 |
| maks. przewidziana liczba (prawdziwe maks. 179) | 144 | 148 |
| precision / recall | 0,923 / 0,868 | 0,924 / 0,876 |
| **mAP@0,5 / mAP@0,5:0,95** | 0,931 / 0,520 | 0,938 / 0,527 |

- **Warianty są nierozróżnialne pod względem MAE:** różnica 0,03 kłosa, 95% przedział ufności
  (bootstrap par obrazów, 5000 losowań) [−0,15; 0,09] obejmuje zero. Wniosek: wynik detektora nie zależy
  istotnie od tego, czy dostał augmentacje domyślne, czy dopasowane do CSRNet.
- Różne mocne strony: `geom` lepszy na obrazach gęstych (> 54: 11,0 vs 13,1; UQ_5 14,6 vs 17,4;
  Utokyo_3 4,7 vs 6,4) i ma niższe RMSE; `default` lepszy na obrazach rzadkich (≤ 34: 1,98 vs 2,15)
  i w dużych domenach Usask_1, Utokyo_1, Utokyo_2.
- **Próg pewności nie „dopasowuje” wyniku do walidacji w istotnym stopniu:** MAE zmienia się tylko
  w zakresie 2,69–2,77 dla progów 0,19–0,25 (krzywa płaska, `threshold_sweep.csv`).
- Wybór wariantu na test: przy remisie MAE oba warianty są oceniane na teście (`default` jako wariant
  główny zgodnie z planem, `geom` jako kontrola). Nic nie jest wybierane na podstawie testu.

### 9.7 Porównanie CSRNet i YOLO na walidacji

CSRNet = geom_scale + cosine (średnia ± odch. z 3 seedów); YOLO = 1 trening na wariant.

| | CSRNet (3 seedy) | YOLO default | YOLO geom |
|---|---|---|---|
| **MAE** | 3,28 ± 0,05 | **2,68** | 2,72 |
| **RMSE** | 5,50 ± 0,14 | 5,04 | **4,51** |
| ≤ 34 kłosy (n = 1156) | 2,68 ± 0,14 | **1,98** | 2,15 |
| 35–54 (n = 266) | 4,22 ± 0,18 | 3,64 | **3,49** |
| > 54 (n = 54) | 11,51 ± 1,74 | 13,06 | **11,04** |
| maks. przewidziana liczba | 137–149 | 144 | 148 |

Domeny (MAE):

| domena (średnio kłosów) | CSRNet (3 seedy) | YOLO default | YOLO geom |
|---|---|---|---|
| UQ_2 (2) | 1,38 ± 0,50 | 1,00 | **0,69** |
| UQ_3 (21) | **2,63 ± 0,08** | 4,07 | 3,86 |
| Utokyo_1 (26; 538 obr.) | 2,09 ± 0,17 | **1,48** | 1,75 |
| Utokyo_3 (26) | 7,56 ± 0,10 | 6,36 | **4,72** |
| Utokyo_2 (28; 456 obr.) | 2,17 ± 0,20 | **1,56** | 1,87 |
| UQ_1 (29) | 7,21 ± 0,24 | **6,95** | 8,73 |
| Usask_1 (30; 200 obr.) | 4,11 ± 0,21 | **2,65** | 2,86 |
| UQ_4 (35) | **4,56 ± 0,21** | 7,43 | 6,73 |
| UQ_6 (38) | 3,14 ± 0,32 | 2,93 | **2,47** |
| NAU_1 (62) | **4,64 ± 0,18** | 5,20 | 5,25 |
| UQ_5 (123) | 15,18 ± 3,12 | 17,43 | **14,60** |

Wnioski (walidacja):
1. **YOLO ma niższy błąd liczenia o ok. 0,6 kłosa na obraz.** Porównanie par obrazów z CSRNet (seed 42):
   różnica MAE 0,58, 95% przedział ufności (bootstrap) [0,43; 0,73] dla `default` i 0,55 [0,38; 0,73]
   dla `geom`; YOLO ma mniejszy błąd na ok. 57–60% obrazów, w każdej grupie. Różnica jest wyraźnie
   większa niż rozrzut CSRNet między seedami (± 0,05), ale YOLO ma tylko po jednym treningu.
2. **Przewaga YOLO pochodzi z obrazów rzadkich i średnich. Na obrazach gęstych (> 54 kłosy) obie
   metody są porównywalne** (11,0–13,1 vs 11,5 ± 1,7) – spodziewana przewaga map gęstości w gęstych
   łanach nie wystąpiła na walidacji, ale nie wystąpiła też przewaga YOLO. Walidacja ma tylko 54 takie
   obrazy (test: 521), więc ta grupa zostanie rozstrzygnięta dopiero na teście.
3. **Domeny:** CSRNet lepszy w trzech małych domenach (UQ_3, UQ_4, NAU_1; 14–30 obrazów), YOLO
   w dużych domenach, które dominują łączne MAE (Utokyo_1, Utokyo_2, Usask_1) oraz w Utokyo_3.
4. **Obie metody mylą się na tych samych obrazach:** korelacja błędów (ze znakiem) CSRNet i YOLO
   default = 0,77. Najtrudniejsze dla obu: najgęstsze obrazy UQ_5 (np. 165 kłosów: CSRNet 122,
   YOLO 125 / 134) i obraz Utokyo_3 z 47 kłosami (CSRNet 6, YOLO 4 / 22).
5. Na obrazie Utokyo_3 z 31 kłosami, na którym CSRNet zawyża (64), YOLO default liczy 28, a YOLO geom 46
   – hipoteza o niepełnych adnotacjach tego obrazu (sekcja 8) jest więc mniej prawdopodobna; zawyżenie
   CSRNet wynika raczej z modelu.

Zastrzeżenia: wynik walidacyjny (walidacja zdominowana przez obrazy rzadkie, 78%); YOLO jeden seed;
inne przepisy treningowe obu metod (sekcja 9.5); próg pewności YOLO wybrany na walidacji (wpływ mały,
patrz 9.6).

Rysunki: `porownanie_grupy_validation`, `porownanie_domeny_validation`, `wyniki_rozrzut_validation_porownanie`,
`porownanie_najgorsze_przypadki_validation` (`python make_figures.py compare`).

---

## 10. Struktura kodu

```
Counting-crops/
├── src/
│   ├── utils.py        # seed, metryki MAE/RMSE, checkpointy (zapis atomowy)
│   ├── density.py      # ramki -> punkty -> mapy gęstości (stała σ, jądro z ramek)
│   ├── dataset.py      # Dataset PyTorch: CSV i obrazy z ZIP, profile augmentacji, NAME_FIXES
│   ├── model.py        # CSRNet
│   └── yolo_utils.py   # YOLO: format etykiet, liczenie przy progu pewności
├── configs/            # YAML: colab_csrnet_*.yaml (11 treningów), colab_yolo26m_*.yaml (2)
├── train.py            # trening CSRNet z wznawianiem
├── evaluate.py         # ocena CSRNet: MAE/RMSE łącznie, per domena, per grupa
├── summarize_runs.py   # zestawienie treningów (najlepsze MAE, średnia z 5 ostatnich ocen)
├── make_figures.py     # rysunki do pracy
├── prepare_yolo.py     # ZIP -> format YOLO (te same adnotacje)
├── train_yolo.py       # trening YOLO (Ultralytics) z wznawianiem
├── evaluate_yolo.py    # ocena YOLO: MAE/RMSE (jak evaluate.py) + mAP
├── notebooks/          # colab_train.ipynb, colab_train_yolo.ipynb, testing.ipynb, nauka
└── docs/               # dane_gwhd.md, yolo_wybor.md, ten raport
```

Dane, archiwa ZIP, checkpointy i katalog `outputs/` nie trafiają do repozytorium (`.gitignore`).

Narzędzia pomocnicze – fragment `src/utils.py` (powtarzalność i metryki):

`src/utils.py`:

```python
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Ustawia ziarna random, NumPy i PyTorch (CPU i wszystkie GPU).

    Przy ``deterministic=True`` włącza deterministyczne warianty operacji cuDNN/PyTorch.
    Trening jest wtedy wolniejszy, a operacje bez deterministycznej implementacji
    zgłaszają ostrzeżenie (``warn_only=True``), zamiast przerywać działanie.

    Uwaga: identyczne wyniki bit po bicie są gwarantowane tylko na tej samej
    wersji bibliotek, sterownika i modelu GPU. Między np. lokalną kartą a Colabem
    wyniki będą zbliżone, ale nie identyczne.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # obejmuje też wszystkie urządzenia CUDA

    if deterministic:
        # wymagane przez cuBLAS do deterministycznych mnożeń macierzy na GPU;
        # musi być ustawione, zanim CUDA zostanie zainicjalizowana
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """Ustawia ziarna random/NumPy w procesie roboczym DataLoadera.

    Użycie: ``DataLoader(..., worker_init_fn=seed_worker, generator=g)``,
    gdzie ``g = torch.Generator().manual_seed(seed)``.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
```

`src/utils.py`:

```python
def count_metrics(pred: Sequence[float], true: Sequence[float]) -> dict[str, float]:
    """MAE i RMSE liczby obiektów na obraz."""
    err = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err**2).mean()))}
```

---

## 11. Otwarte kwestie i dalsze kroki

1. ~~YOLO: oba warianty~~ – zrobione 2026-11-18 (sekcje 9.6–9.7); progi pewności ustalone na walidacji
   (0,22 i 0,19).
2. Ewentualnie powtórzenie wybranego YOLO z 2 dodatkowymi ziarnami (jak CSRNet), jeśli pozwoli
   budżet (PLGrid).
3. **Jednorazowa ocena na teście:** CSRNet geom_scale + cosine (3 ziarna) i wybrany YOLO; porównanie
   łącznie, w grupach i w domenach; mAP osobno.
4. Odświeżenie rysunków wyników z kompletem treningów; rysunek najgorszych przypadków.
5. Pytania wysłane do promotora (bez odpowiedzi): (a) kryterium wyboru modelu przy niezbalansowanej
   walidacji (najlepsza epoka / średnia z ostatnich ocen / ostatnia epoka); (b) augmentacje YOLO
   (domyślne vs dopasowane do CSRNet) i wersja YOLO. Wobec braku odpowiedzi przyjęto: (a) oba kryteria
   raportowane, model `best.pt`, przy cosinusowym lr różnica mała; (b) dwa warianty augmentacji YOLO
   (sekcja 9.3), YOLO26m.

---

## 12. Źródła

(Sekcja 13, komplet eksperymentów i wyników do 30.11, jest na końcu dokumentu.)

Metody i augmentacje (podane z pamięci – zweryfikować dane bibliograficzne przed cytowaniem):
- Li Y., Zhang X., Chen D., *CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly
  Congested Scenes*, CVPR 2018.
- Zhang Y. i in., *Single-Image Crowd Counting via Multi-Column Convolutional Neural Network*, CVPR 2016
  (geometry-adaptive kernel).
- Lempitsky V., Zisserman A., *Learning to Count Objects in Images*, NeurIPS 2010 (mapy gęstości).
- Shorten C., Khoshgoftaar T. M., *A survey on Image Data Augmentation for Deep Learning*,
  Journal of Big Data, 2019.
- Loshchilov I., Hutter F., *SGDR: Stochastic Gradient Descent with Warm Restarts*, ICLR 2017.
- Madec S. i in., *Ear density estimation from high resolution RGB imagery using deep learning technique*,
  Agricultural and Forest Meteorology, 2019.
- Simonyan K., Zisserman A., *Very Deep Convolutional Networks for Large-Scale Image Recognition*, ICLR 2015 (VGG-16).

Dane:
- David E. i in., *Global Wheat Head Dataset 2021: more diversity to improve the benchmarking of wheat head
  localization methods*, arXiv:2105.07660; wersja czasopiśmiennicza: Plant Phenomics 2021,
  doi:10.34133/2021/9846158.
- David E. i in., *Global Wheat Head Dataset 2021*, Zenodo, v1.0, DOI 10.5281/zenodo.5092309.
- Koh P. W. i in., *WILDS: A Benchmark of in-the-Wild Distribution Shifts*, ICML 2021.

YOLO (szczegóły i status przeczytania w `docs/yolo_wybor.md`):
- WheatHead-26M: *Cross-Domain Wheat Head Detection and Counting Using YOLOv8 and YOLO26*, IEEE WIECON-ECE 2026,
  https://github.com/shawna175/WheatHead-26M
- Ultralytics, dokumentacja YOLO26: https://docs.ultralytics.com/models/yolo26 ; konfiguracja:
  https://docs.ultralytics.com/usage/cfg/ ; augmentacje: https://docs.ultralytics.com/guides/yolo-data-augmentation
- Ultralytics, *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*, arXiv:2606.03748, 2026.
- Zang H. i in., *Automatic detection and counting of wheat spike based on DMseg-Count*, Scientific Reports
  14:29676, 2024, doi:10.1038/s41598-024-80244-1.
- *Wheat spike and spikelet detection and counting from high-resolution digital imagery using YOLO with
  Oriented Bounding Boxes*, Scientific Reports, 2026 (mAP a dokładność liczenia).


---

## 13. Komplet eksperymentów i wyników (18.11–30.11.2026)

Ta sekcja uzupełnia sekcje 1–11 (stan na 17.11). Szczegóły dzień po dniu: `docs/dziennik.md`; analizy: notebooki
`analysis/01…16`; zestawienie z wnioskami: `results/analysis/podsumowanie.md`.

### 13.1 Zasady, których się trzymałam

- Każdy eksperyment: jedna zmiana względem modelu odniesienia, **reguła decyzji zapisana w dzienniku przed treningiem**,
  wybór tylko na walidacji.
- Zbiór testowy: oceniany raz na model, po decyzji, niezależnie od wyniku; wynik testu nie zmienia decyzji.
  Wyjątek opisany jako analiza po fakcie (post hoc): układ 2 × 2 augmentacja × harmonogram (13.6), bez wpływu na wybór modeli.
- Wariant = średnia ± odchylenie z 3 ziaren (42, 43, 44), bez wybierania „najlepszego ziarna”.
- Porównanie CSRNet z YOLO na tych samych 1382 zdjęciach testowych; MAE/RMSE osobno od mAP.

### 13.2 Treningi i sprzęt

| grupa | modele | sprzęt | czas jednego treningu |
|---|---|---|---|
| CSRNet 60 epok (seria wariantów, 3 ziarna crop_only i geom_scale + cos) | 11 | T4 (Colab) | 6,3–7,0 h |
| CSRNet 120 epok, seed 42 | 1 | T4 (Colab) | 13,2 h |
| CSRNet 120 epok, seed 43/44; kara za liczbę λ = 0,01 / 0,1 / 1; known80 | 6 | A100 40 GB (PLGrid, Athena) | 3,3–4,2 h |
| YOLO26m default / geom, seed 42; geom seed 43 | 3 | T4 (Colab) | 4,8–6,4 h |
| YOLO26m default seed 43/44, geom seed 44; YOLOv8m, YOLO11m (default, geom); YOLO known80 | 8 | A100 (PLGrid) | 0,5–1,2 h |

Biblioteki takie same (torch 2.14.1+cu130, Ultralytics 8.4.215); Python 3.13.16 (Colab) vs 3.13.5 (Athena).
Każdy trening ma zapisany commit (`git_commit.txt`), na Athenie także numer zadania SLURM (`slurm_info.txt`).
Kod treningu między commitami różni się tylko fragmentami włączanymi kluczami `count_loss_weight` i `train_indices_file`.
Grant PLGrid: PLG/2026/020402 (ACK Cyfronet AGH). Infrastruktura: `slurm/train.sh`, `slurm/test.sh`, `docs/plgrid.md`.

### 13.3 Reguły i decyzje (walidacja, 1476 zdjęć)

| eksperyment | reguła (przed startem) | wynik | decyzja |
|---|---|---|---|
| CSRNet 120 vs 60 epok | poprawa, jeśli najlepsze MAE < 3,18 i średnia 5 ostatnich < 3,55 (seed 42); potem: różnica średnich > 2 sd (3 ziarna) | 2,942 ± 0,012 vs 3,280 ± 0,052 (ostatnie 5: 3,161 ± 0,043 vs 3,645 ± 0,047) | **120 epok = główny CSRNet** |
| YOLO26m default vs geom | różnica realna, jeśli > rozrzut ziaren | 2,665 ± 0,107 vs 2,692 ± 0,078 | nie do odróżnienia; **główny = default** (ustalony wcześniej), geom = kontrola |
| kara za liczbę λ = 0,01 / 0,1 / 1 | lepsza, jeśli oba kryteria < odniesienia − 0,1 | najlepsze 2,99 / 2,88 / 2,96; ostatnie 5: 3,40 / 3,49 / 3,46 (odn. 2,94 i 3,16) | **brak wykrywalnej poprawy**; główny CSRNet bez zmian |
| generacje YOLO (1 ziarno) | różnice < rozrzutu ziaren YOLO26m = nierozstrzygnięte | v8m 2,70 / 2,79; 11m 3,06 / 3,02; 26m 2,67 / 2,69 | na walidacji v8m ≈ 26m, 11m wstępnie gorszy; główny YOLO bez zmian |
| known80 | wybór epoki i progu na oficjalnej walidacji | CSRNet 3,03, YOLO 3,14 | ocena na znanych i nowych polach (13.8) |

### 13.4 Wyniki na teście (1382 zdjęcia; średnia ± sd z ziaren)

| model | ziarna | MAE test | RMSE | bias | ≤34 | 35–54 | >54 | MAE wal. |
|---|---|---|---|---|---|---|---|---|
| baseline (średnia treningu 44,8) | – | 21,63 | – | – | – | – | – | 19,12 |
| CSRNet crop_only (60 ep.) | 3 | 15,26 ± 0,32 | 20,49 | −10,4 | 10,3 | 10,6 | 23,2 | 3,85 |
| CSRNet geom_scale + cos (60 ep.) | 3 | 17,65 ± 0,48 | 28,26 | −8,5 | 15,2 | 13,4 | 23,2 | 3,28 |
| **CSRNet geom_scale + cos (120 ep.)** | 3 | **17,73 ± 0,77** | 28,52 | −9,9 | 14,0 | 14,1 | 23,9 | 2,94 |
| **YOLO26m default** | 3 | **9,77 ± 1,33** | 13,09 | −6,5 | 7,4 | 8,7 | 12,6 | 2,66 |
| YOLO26m geom | 3 | 9,65 ± 0,46 | 13,07 | −7,8 | 7,2 | 8,2 | 12,9 | 2,69 |
| YOLOv8m default / geom | 1 | 11,52 / 11,35 | | −10,7 / −10,4 | | | 15,7 / 16,0 | 2,70 / 2,79 |
| YOLO11m default / geom | 1 | 12,87 / 11,84 | | −9,8 / −10,8 | | | 17,6 / 16,5 | 3,06 / 3,02 |
| CSRNet 120 ep. + kara λ = 0,01 / 0,1 | 1 | 18,99 / 17,92 | | −8,9 / −9,8 | | | 24,2 / 23,7 | 2,99 / 2,88 |
| CSRNet 120 ep. + kara λ = 1 | 1 | 16,74 | | −12,7 | 10,2 | 14,1 | 24,3 | 2,96 |
| CSRNet 120 ep. / YOLO26m, 80% treningu | 1 | 18,33 / 11,81 | | −10,9 / −10,3 | | | 24,8 / 18,0 | 3,03 / 3,14 |

Zysk względem baseline'u: CSRNet 120 epok −18%, crop_only −29%, YOLO26m default −55%.
mAP na teście (IoU NMS 0,7): YOLO26m default 0,728 / 0,354 (mAP50 / mAP50-95, średnia 3 ziaren), geom 0,744 / 0,365;
YOLOv8m 0,726 / 0,350 i 0,724 / 0,336; YOLO11m 0,655 / 0,304 i 0,715 / 0,348.

Bootstrap w parach (`results/analysis/komplet_bootstrap.csv`; |błąd| uśredniony po ziarnach; 95% CI po domenach, 18 pól):
- CSRNet 120 ep. − YOLO26m default: **+7,96 [+3,06; +13,25]**, istotne w każdej grupie liczby kłosów;
- CSRNet crop_only − YOLO26m default: +5,50 [+3,00; +8,13];
- CSRNet 120 ep. − crop_only: +2,47 [−2,59; +7,17] (nieistotne po domenach);
- CSRNet 120 − 60 epok: +0,08 [−1,16; +1,26]; YOLO default − geom: +0,12 [−1,48; +1,69] (oba bez różnicy);
- YOLOv8m − YOLO26m: +1,75 [+0,57; +2,93] (default), +1,70 (geom); YOLO11m − YOLO26m: +3,10 [+1,05; +5,52], +2,19 (wszystkie istotne);
- kara λ = 0,01 − bez kary: +1,26 [+0,03; +3,17] (gorzej); λ = 0,1: +0,18 [−0,40; +0,96] (bez różnicy); λ = 1: −0,99 [−2,87; +0,61]
  (po zdjęciach [−1,46; −0,55]; zysk tylko w ≤ 34, kosztem większego zaniżania).

### 13.5 Najważniejsze ustalenia (z uzasadnieniem)

1. **YOLO26m liczy kłosy na nowych polach ok. 1,8 raza dokładniej niż CSRNet** (9,8 vs 17,7 MAE; różnica istotna także przy
   losowaniu całych pól i w każdej grupie liczby kłosów). Wniosek trzyma się na wszystkich ziarnach obu metod.
2. **Przewaga YOLO pochodzi głównie z 7 z 18 domen** (KSU_1–4, Terraref_1–2, Ukyoto_1), w których CSRNet jest gorszy we
   wszystkich ziarnach. W pozostałych 11 domenach (717 zdjęć) MAE jest podobne: CSRNet 120 epok 7,13 ± 0,23, YOLO 7,49 ± 0,55
   (podział wybrany po obejrzeniu wyników, więc to obserwacja, nie test hipotezy). Te 7 domen wyróżnia mała ostrość zdjęć
   (13.10), a nie gęstość ani rozmiar kłosów.
3. **Dwa wzory katastrofalnych błędów CSRNet, stabilne na 3 ziarnach:** zapaść w KSU (80–117 zdjęć z > 40 kłosami przewidzianych
   poniżej 15; YOLO 0–9) i fałszywe zliczenia na prześwietlonych zdjęciach Terraref z ≤ 15 kłosami (13–17 zdjęć powyżej 50; YOLO 1–4).
4. **Na znanych polach metody są równe** (13.8, 13.11): CSRNet rMAE 7,3%, YOLO 9,6% z progiem z oficjalnej walidacji,
   7,2% z progiem dobranym na znanych polach. Na nowych polach CSRNet 37,6% vs YOLO 24,2%. To wyjaśnia rozbieżność z literaturą
   (CSNet, losowy podział).
5. **Walidacja nie przewiduje kolejności wariantów CSRNet na teście:** korelacja rang MAE walidacja–test między 7 wariantami
   CSRNet −0,82 (dla 6 wariantów YOLO +0,89). Walidacja (11 domen, głównie rzadkie zdjęcia, kłosy 88 px) nie zawiera pól
   podobnych do KSU i Terraref.
6. **Dłuższy trening CSRNet (120 epok)** poprawił walidację (−0,34, ok. 7 sd), a na teście nie zmienił nic (+0,08 ± ok. 1).
   Wcześniejsza obserwacja „120 epok gorsze na teście” (seed 42: +0,36) była cechą jednego ziarna.
7. **Augmentacja skali w CSRNet** pomaga w gęstych polach UQ (−9 do −16 MAE) i szkodzi w KSU i Terraref (+5 do +15), we
   wszystkich parach ziaren; harmonogram cosinusowy dokłada ok. +1,3 (13.6). W YOLO wariant geom ma odwrotny wzór
   w domenach (UQ +5 do +6,5, KSU −3 do −6), a łącznie oba warianty YOLO są równe.
8. **Generacje YOLO:** YOLO26m jest na teście lepszy od YOLOv8m (o ok. 1,7) i YOLO11m (o 2,2–3,1), głównie na zdjęciach
   z > 34 kłosami; na walidacji v8m ≈ 26m. Przewaga detekcji nad CSRNet nie zależy od generacji (każdy YOLO: 11,3–12,9 < CSRNet 17,7).
9. **Kara za liczbę w stracie** (sugestia promotora) nie poprawiła walidacji (reguła niespełniona dla λ = 0,01 / 0,1 / 1) ani zaniżania
   (bias gorszy). Na teście λ = 1 była lepsza o ok. 1 kłos (nieistotne po domenach), wyłącznie przez mniej fałszywych zliczeń
   na rzadkich zdjęciach, kosztem większego zaniżania; wyniku testu nie używam do wyboru.
10. **Zaniżanie w gęstych łanach** dotyczy wszystkich modeli: nachylenie predykcja vs prawda < 1 na każdym ziarnie
    (CSRNet 120 epok 0,59–0,65; YOLO26m 0,77–0,88; crop_only 0,54–0,55). Rozmiar kłosów i zasłanianie nie tłumaczą go (notebook 13).
11. **Zmienność między ziarnami na teście jest dużo większa niż na walidacji:** YOLO26m default 8,46 / 9,71 / 11,13
    (sd 1,33 vs 0,11 na walidacji), głównie przez KSU (MAE 8,9–20,1). Wynik jednego treningu na nowych polach jest niepewny.
12. **Koszt:** YOLO26m ma 20,4 M parametrów (CSRNet 16,3 M), ale ok. 5 × mniej operacji (175 vs 866 GFLOPs) i liczy
    2,7 × szybciej (62 vs 171 ms na zdjęcie, T4).

### 13.6 Augmentacja skali vs harmonogram (analiza po fakcie, seed 42)

| test MAE | stały lr | cosinus |
|---|---|---|
| bez augmentacji | 14,96 | 16,49 |
| geom_scale | 17,13 | 18,19 |

Efekt augmentacji +1,94 (95% CI po domenach [−2,67; 6,09]; zależy od pól), cosinusa +1,30 ([0,18; 2,60]), interakcja −0,46
(brak). Cosinus nie obniżył MAE ani na walidacji (+0,28), ani na teście; trafił do wariantu głównego ze względu na stabilność
ostatnich epok (sd 0,12 vs 0,85).

### 13.7 Kara za liczbę (szczegóły)

Strata = MSE map (× 100) + λ · |suma mapy / 100 − liczba kłosów| na wycinek 256 px. Pod koniec treningu kara stanowi ok. 1% (λ = 0,01),
8% (0,1) i ok. połowę (1,0) straty. Żadna λ nie spełnia reguły; bias walidacyjny −1,18 / −1,26 / −1,28 vs −0,68 bez kary;
MAE > 54 na walidacji 10,7 / 10,4 / 9,0 vs 9,9 ± 0,8 (w granicach rozrzutu). Końcówka treningu mniej stabilna (sd ostatnich 5 ocen do 0,15).
Test (raz, po decyzji): 18,99 / 17,92 / 16,74 vs 17,73 ± 0,77. λ = 1 jest na teście lepsza o ok. 1 kłos (nieistotne po domenach): poprawia
zdjęcia ≤ 34 (−3,8; mniej fałszywych zliczeń w Terraref, 8 zamiast 13–17 zdjęć), ale zwiększa zaniżanie (bias −12,7 vs −9,9). Wyniku testu
nie używam do wyboru (reguła walidacyjna niespełniona; 1 ziarno).

### 13.8 Znane vs nowe pola (known80)

Podział `splits/known_fields_seed42.json` (`make_split_known_fields.py`): w każdej z 18 domen uczących losowo 80% do treningu
(2926 zdjęć) i 20% do testu znanych pól (731), seed 42, kontrola duplikatów SHA-256. Modele: główny CSRNet (120 epok) i główny YOLO
(YOLO26m default), wszystko inne bez zmian; próg YOLO z oficjalnej walidacji.

| rMAE (MAE) | znane pola (731) | nowe pola (oficjalny test, 1382) | wzrost |
|---|---|---|---|
| CSRNet | **7,3%** (3,28) | 37,6% (18,33) | 5,1 × |
| YOLO26m | 9,6% (4,30) | **24,2%** (11,81) | 2,5 × |

YOLO na znanych polach zawyża (bias +3,15): próg pewności z innych pól nie pasuje do pól treningowych. Z progiem dobranym
krzyżowo na połówkach testu znanych pól YOLO ma rMAE 7,2% (bias +0,18), czyli tyle co CSRNet (13.11, A7). Ograniczenia: 1 ziarno;
sąsiednie wycinki tego samego zdjęcia mogą trafić do treningu i testu znanych pól (test znanych pól jest przez to łatwiejszy).

### 13.9 Co jest w repozytorium

- notebooki `analysis/01–16` (16: komplet modeli, odporność na ziarna, generacje, kara, known80, domeny z ziarnami);
- tabele `results/analysis/komplet_*.csv`, rysunki `figures/komplet_*.{pdf,png}` i wcześniejsze (lista w `podsumowanie.md`);
- skrypty: `save_predictions.py`, `measure_cost.py`, `make_split_known_fields.py`, `slurm/{train,test,setup_env}.sh`,
  `slurm/{pobierz_wyniki,pobierz_eval_test}.ps1`.

### 13.10 Czym różnią się domeny, w których YOLO wygrywa (notebook 17, analiza po fakcie)

Cechy zdjęć liczone na pomniejszeniu 512 px dla wszystkich 1382 zdjęć testowych i 655 uczących (do 40 na domenę): jasność, kontrast,
odsetek pikseli > 235, nasycenie, ExG = 2g − r − b, ostrość (wariancja laplasjanu), ExG i jasność w ramkach kłosów minus tło,
odległość domeny od najbliższej domeny uczącej. Przewaga YOLO = rMAE CSRNet − rMAE YOLO (3 ziarna).

- **Ostrość** jako jedyna wyraźnie odróżnia grupy: mediany 164–630 w 7 domenach z przewagą YOLO, 1621–3929 w 11 pozostałych
  (ρ = −0,61 na 18 domenach). Wycinki w pełnej rozdzielczości (`figures/domeny_wycinki_ostrosc.png`) pokazują miękkie, nieostre
  zdjęcia w KSU, Terraref i Ukyoto_1. Miękkie zdjęcia są też w treningu (Rres_1, ULiège, Inrae_1, Arvalis_5/6/8/10).
- Gęstość, rozmiar kłosa, jasność, kraj i faza rozwoju nie odróżniają grup (|ρ| ≤ 0,11; faza post-flowering w obu grupach).
- Dwa mechanizmy: KSU i Ukyoto_1 mają bardziej zielone kłosy (ExG 0,19–0,31 vs 0,14 w treningu); w KSU zdjęcia bardziej rozmyte
  i z kłosami bardziej zielonymi od tła mają silniejszą zapaść CSRNet (ρ = 0,46 i −0,42 z błędem; YOLO 0,20 i −0,22).
  Terraref ma prześwietloną glebę (4,6% i 21% pikseli > 235 vs 0,17% w treningu; Terraref_1 najdalej od treningu: 10 vs 1–3,5);
  w Terraref jaśniejsze zdjęcia mają większe fałszywe zliczenia CSRNet (ρ = 0,57; YOLO 0,23).
- Hipoteza (do Dyskusji, niesprawdzona): CSRNet opiera gęstość na drobnej teksturze kłosa, której brakuje na miękkich zdjęciach
  i którą udaje ziarnista, jasna gleba; YOLO uczy się kształtu całego obiektu. Możliwy test bez zbioru testowego: sztuczne
  rozmycie zdjęć walidacyjnych i porównanie spadku MAE obu metod.

### 13.11 Analizy uzupełniające z 5.12 (notebook 18; post hoc, bez treningu)

- **A2, kryteria walidacji:** korelacja rang z MAE testu (9 wariantów CSRNet / 6 detektorów): MAE −0,69 / +0,89; średnia MAE po domenach
  −0,55 / +0,71; średnia rMAE po domenach −0,71 / +0,60; średnia po 3 grupach −0,52 / +0,20; najgorsza domena −0,52 / +0,09; ważenie
  udziałem grup w teście −0,52 / +0,09. Żadne kryterium nie naprawia wyboru dla CSRNet; dla YOLO najlepsze jest zwykłe MAE.
- **A3, nasycenie:** wycinki treningowe crop_only (73 140 losowań) mają mediana 3, p99 8, maks. 17 kłosów; geom_scale p99 13, maks. 33;
  okna 256 px na UQ_5 mediana 8, 43% powyżej p99 crop_only. Potwierdza wyjaśnienie nasycenia (`figures/uzup_nasycenie_wycinki`).
- **A4, Terraref:** na zdjęciach z fałszywymi zliczeniami (17; prawda 4, suma mapy 130) 108 kłosów pochodzi z komórek ≥ 0,01; udział tła
  < 0,01 17% (inne zdjęcia 16–29%). Próg na mapie z walidacji = 0 (każdy próg pogarsza walidację). Fałszywe zliczenia to plamki, nie tło.
- **A5, ≥ 100 kłosów:** 81 zdjęć; CSRNet − YOLO +0,45, CI po zdjęciach [−1,70; +2,84], po domenach [−3,77; +6,29]: porównywalne.
- **A7, known80, próg YOLO ze znanych pól** (krzyżowo na połówkach, progi 0,26 / 0,28): rMAE 7,2%, bias +0,18 (z progiem z walidacji 9,6%,
  +3,15); CSRNet 7,3%. Przewaga CSRNet na znanych polach znika.
- **A1 (rozmycie walidacji) i A6 (YOLO bez NMS):** `blur_test.py`, `nms_free_eval.py`, `notebooks/colab_extra_analyses.ipynb`; wyniki po Colabie.
- **Rysunki (5.12):** wspólny styl (`analysis/common.py`: kolory CSRNet niebieski / crop_only fioletowy / YOLO zielony / YOLO geom żółty;
  bez tytułów wewnątrz rysunków), rysunek augmentacji z wierszem geom_scale (`outputs/figures/dane_augmentacja`), „ramka czy mapa”
  (`figures/ramka_czy_mapa`, `ramka_czy_mapa_2panele`), przykładowe zdjęcia (`figures/przyklady_zdjec`); notebook 19.

### 13.12 A1, A6 i eksperymenty uzupełniające B1–B4 (6.12; post hoc)

- **A1, rozmycie walidacji** (σ = 0–4 px, 3 ziarna): MAE CSRNet 2,94 → 3,74 → 8,53 → 14,51 → 21,08 (×7,2), YOLO 2,67 → 3,36 → 5,74 →
  8,91 → 13,51 (×5,1); bias CSRNet ≈ −MAE (zaniżanie, mapa gaśnie), YOLO ok. −4. Przy σ = 1 (ostrość ok. 370, jak pola KSU/Terraref)
  obie metody ×1,27. Wspiera hipotezę tekstury dla silnego rozmycia; samo umiarkowane rozmycie nie tłumaczy całej różnicy.
- **A6, YOLO26m bez NMS:** walidacja 2,76 vs 2,67, test 10,84 vs 9,77 (z NMS lepiej); H2 (NMS usuwa kłosy) nie wsparta.
- **A4 na 3 ziarnach:** próg na mapie z walidacji = 0 dla każdego ziarna; fałszywe zliczenia to plamki.
- **B1–B4** (PLGrid, zadania 3612030–3612035, commit 6adbcbf; reguła: oba kryteria walidacyjne lepsze o > 0,1 od 2,942 / 3,161):
  B1 s = 1000: 3,14 / 3,48, test 19,72 (gorzej); **B2 wycinek 512: 2,64 / 2,84 (reguła spełniona), test 14,88** (−2,85, CI po domenach
  [−4,25; −1,46]); **B3 augmentacja odpornościowa (3 ziarna): 3,34 / 3,58 (gorzej), test 13,01 ± 0,18** (−4,72 [−7,89; −1,50];
  Terraref 20,7 → 9,7, fałszywe zliczenia 15 → 0,3, zapaść KSU 98 → 16, nachylenie 0,80); B4 DM-Count v1: trening zapadł się
  (mapa ≈ 0, MAE wal. 30) przez skalę kosztu OT w pikselach; v2 ze współrzędnymi znormalizowanymi przygotowana (`dm_norm_coords`).
- Wniosek: przyczyny błędów CSRNet z notebooka 17 (prześwietlona gleba, miękkie zdjęcia) dają się w dużej części usunąć augmentacją
  celowaną w te warunki, ale tylko na teście; walidacja tego nie wykrywa. YOLO26m pozostaje dokładniejsze (9,8 vs 13,0).
- **Modele B na rozmytej walidacji** (A100, `slurm/blur.sh`): MAE przy σ = 0 / 2 / 4: CSRNet 120 epok 2,94 / 8,53 / 21,08 (×7,2); B1 3,14 / 9,56 /
  23,25 (×7,4); B2 2,64 / 8,78 / 20,41 (×7,7); **B3 3,34 / 5,20 / 8,51 (×2,6; bias −5,9 przy σ = 4, ≈ 0 do σ = 3)**; YOLO26m 2,67 / 5,74 / 13,51 (×5,1).
  B3 nie zapada się przy rozmyciu (ale rozmycie było w jego treningu); poprawa B2 na teście nie wynika z odporności na rozmycie.
- **B4 DM-Count v2** (współrzędne znormalizowane): krótka próba zapadnięta (−0,05 ± 0,003 vs 23,9 ± 8,0 dla MSE) → przerwany. B4 nieudany (2 próby).
- **B2 ziarna 43/44** (walidacja): najlepsze MAE 2,657 ± 0,045 vs 2,942 ± 0,012; średnia 5 ostatnich 2,887 ± 0,100 vs 3,160 ± 0,043 → reguła spełniona na 3 ziarnach. Test ziaren 43/44 w toku.
- **B2 test, 3 ziarna:** 15,36 ± 0,41 (−2,37 vs CSRNet 120 epok, CI po domenach [−3,62; −1,13]); gorszy od B3 (13,01) i YOLO (9,77). Rozmycie jak CSRNet.
- **B6 generacje YOLO (3 ziarna, test):** YOLO26m 9,77 / 9,65 (default / geom), YOLOv8m 10,09 / 10,97, YOLO11m 11,22 / 11,66; żadna różnica nie spełnia reguły (> 2 sd i CI po domenach bez 0).
- **B8 Faster R-CNN:** walidacja 2,92, test 11,36 (bias −11,1); vs YOLO26m +1,59 (CI po domenach [−0,47; +4,20]), vs CSRNet −6,37; bez zapaści i fałszywych zliczeń, słaby na UQ (20,0).
- **B7 known80 (3 ziarna), rMAE znane / nowe:** CSRNet 8,3 / 36,2; YOLO 7,2 (próg ze znanych pól) / 22,9 → na znanych równe (w 2 sd), na nowych CSRNet +13,3 pp.
- **B10 known80g bez przecieku (3 ziarna):** CSRNet 7,7 / 35,9; YOLO 7,2 / 23,4. Przeciek nie zaniżał błędu (zmiana ≤ 0,6 pp). Rysunek `uzup_znane_nowe_pola.png`.
- **B4 DM-Count v3** (softplus, bias z danych, min_mass, w_ot 1,0; diagnoza `check_dm_count.py`): krótka próba bez zapadnięcia (masa 2,81 na wycinek), ale predykcje stałe (44,93 ± 0,00) → kryterium niespełnione, B4 zamknięty jako nieudana adaptacja (3 próby).
- **Symulacja z drona** (zdjęcia testowe pomniejszone ×1–×4, kłos 48 → 12 px; bez treningu, 3 ziarna): MAE CSRNet 17,7 / 18,6 / 29,2 / 38,2; YOLO 9,8 / 15,1 / 28,2 / 36,0. Wszystkie modele zawodzą (zaniżanie); CSRNet traci względnie wolniej (×2,2 vs ×3,7), różnica maleje do 0,9 przy ×3 (nieistotna), ale CSRNet nigdzie nie wygrywa. Rysunek `uzup_dron.png`.
