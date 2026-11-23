# Counting-crops

Praca inżynierska: estymacja liczby roślin uprawnych na podstawie map gęstości,
z porównaniem do metody detekcji. Kandydat na zbiór danych: GWHD 2021
(Global Wheat Head Detection).

## Struktura

```
Counting-crops/
├── src/
│   ├── utils.py      # seed, metryki MAE/RMSE, checkpointy
│   ├── density.py    # ramki -> punkty -> mapy gęstości
│   ├── dataset.py    # Dataset PyTorch: CSV i obrazy z archiwum ZIP GWHD 2021
│   ├── model.py      # CSRNet
│   └── yolo_utils.py # YOLO: format etykiet, liczenie kłosów z detekcji przy progu pewności
├── configs/          # parametry eksperymentów (YAML)
├── train.py          # trening z checkpointami i wznawianiem
├── evaluate.py       # MAE/RMSE łącznie, per domena i per grupa liczby kłosów
├── make_figures.py   # rysunki do pracy (PDF + PNG) w outputs/figures/
├── summarize_runs.py # zestawienie treningów: najlepsze val MAE i średnia z 5 ostatnich ewaluacji
├── prepare_yolo.py   # GWHD 2021 z ZIP-a -> format YOLO (te same adnotacje co CSRNet)
├── train_yolo.py     # trening YOLO (Ultralytics) z wznawianiem
├── evaluate_yolo.py  # YOLO: MAE/RMSE liczby kłosów (jak evaluate.py) i osobno mAP
├── docs/             # opis danych, wybór YOLO, raport z eksperymentów, dziennik projektu (dziennik.md)
├── notebooks/        # nauka, eksploracja, testy
├── analysis/         # notebooki analiz wyników (czytają CSV z predykcjami, nie trenują)
├── results/analysis/ # tabele CSV z analiz
├── figures/          # rysunki z analiz (PDF do pracy, PNG do slajdów)
├── data/             # dane lokalne - NIE trafiają do Gita
│   └── raw/zenodo/gwhd_2021.zip
├── outputs/          # wyniki treningów - NIE trafiają do Gita
├── requirements.txt
└── README.md
```

## Środowisko (Windows, PowerShell)

Jednorazowo - utworzenie środowiska z Pythona 3.12:

```powershell
py -3.12 -m venv .venv
```

Za każdym razem przed pracą - aktywacja:

```powershell
.\.venv\Scripts\Activate.ps1
```

Jeśli PowerShell zgłasza błąd o „running scripts is disabled”, jednorazowo:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Instalacja bibliotek (w aktywnym środowisku):

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch instaluje się osobno, bo wariant zależy od karty GPU.
Lokalnie (GTX 1050 Ti, architektura Pascal, sterownik 552.22) używamy wariantu
CUDA 12.6 - nowsze warianty (CUDA 13.x) nie obsługują już kart Pascal:

```powershell
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Sprawdzenie (powinno wypisać `True` i listę zawierającą `sm_61`):

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

W Google Colab PyTorch jest już zainstalowany - nie instaluj go ponownie.

## Dane

Danych nie ma w repozytorium. Źródło: oryginalne wydanie GWHD 2021 z Zenodo,
https://zenodo.org/records/5092309 (DOI 10.5281/zenodo.5092309, wersja 1.0, CC BY 4.0).
Plik `gwhd_2021.zip` (10,2 GB, MD5 `22b4b542c9ae7e056d7fcdeae9ecaed5`) umieść **bez rozpakowywania** w:

```
data/raw/zenodo/gwhd_2021.zip
```

Kod czyta obrazy i pliki CSV bezpośrednio z archiwum. Inną lokalizację ustawia się polem `data_zip`
w pliku konfiguracyjnym. Opis danych, wykryte błędy wydania i sposób ich obsługi: `docs/dane_gwhd.md`.

## Uruchomienie notebooka

```powershell
.\.venv\Scripts\Activate.ps1
jupyter notebook notebooks/nauka_01_mapa_gestosci.ipynb
```

Albo otwórz plik `.ipynb` w VS Code i wybierz kernel `.venv (Python 3.12)`.

## Trening

```powershell
.\.venv\Scripts\Activate.ps1
python train.py --config configs/smoke.yaml                                 # nowy trening
python train.py --config configs/smoke.yaml --resume outputs/smoke/last.pt  # wznowienie
```

Parametry eksperymentu są w plikach `configs/*.yaml`. Wyniki trafiają do `outputs/<run_name>/`
(folder ignorowany przez Git): `history.csv`, `predictions_val_best.csv`, `last.pt` (co epokę),
`best.pt` (najlepsze val MAE), `config.yaml`, `subsets.json`.

`configs/smoke.yaml` to tylko test działania kodu (32 obrazy) - jego wyników nie raportujemy.

Augmentację zbioru uczącego wybiera pole `augmentation`: `crop_only` (sam losowy wycinek, domyślnie),
`thesis_aug` (wycinek + odbicie poziome p=0,5 + jasność i kontrast ±15%) albo `geom_scale` (wycinek
w losowej skali ×0,6–1,4 + odbicie + obrót o wielokrotność 90°). Walidacja i test są zawsze bez
augmentacji.

Inne pola eksperymentów (brak pola = wartość domyślna, czyli zachowanie wcześniejszych treningów):
`kernel` - `fixed` (stała `sigma`, domyślnie) albo `box` (sigma pozioma i pionowa = `box_sigma_factor`
× szerokość / wysokość ramki); `lr_schedule` - `constant` (domyślnie) albo `cosine`; `crop_size`.

Zestawienie wszystkich treningów (poza `smoke*`) w `outputs/runs_summary.csv`:

```powershell
python summarize_runs.py
```

## Ewaluacja

```powershell
python evaluate.py --checkpoint outputs/<run>/best.pt                        # cały zbiór walidacyjny
python evaluate.py --checkpoint outputs/<run>/best.pt --split test --allow-test  # tylko końcowa ocena
```

Wyniki w `outputs/<run>/eval_<split>/`: predykcje per obraz, MAE/RMSE (łącznie, per domena,
per grupa liczby kłosów) i progi grup (kwantyle liczby kłosów w zbiorze uczącym).
Zbiór testowy wymaga `--allow-test` - nie wybieramy na nim modelu ani hiperparametrów.

## Trening w Google Colab

Otwórz `notebooks/colab_train.ipynb` w Colabie (link „Open in Colab” na górze notebooka),
ustaw GPU i uruchom wszystko. Notebook pobiera kod z GitHuba, archiwum z Zenodo na dysk Colaba
(w każdej sesji; opcjonalnie trzyma kopię na Dysku Google, ale zajmuje ona 10,2 GB),
a wyniki zapisuje do `MyDrive/counting-crops/outputs/`.
Po rozłączeniu sesji wystarczy uruchomić wszystko ponownie - trening wznowi się od `last.pt`.
Konfiguracje dla Colaba: `configs/colab_*.yaml`.

## YOLO (Google Colab)

Otwórz `notebooks/colab_train_yolo.ipynb` w Colabie, wybierz `CONFIG` i uruchom wszystko.
Notebook doinstalowuje `ultralytics` (wersja zapisuje się do `outputs/<run>/versions.txt`),
przygotowuje zbiór YOLO (`prepare_yolo.py`), trenuje (`train_yolo.py`, wznawianie od `weights/last.pt`)
i ocenia `best.pt` na walidacji (`evaluate_yolo.py`).

Konfiguracje (różnią się tylko augmentacjami): `configs/colab_yolo26m_default.yaml` (domyślne augmentacje
Ultralytics) i `configs/colab_yolo26m_geom.yaml` (augmentacje jak w najlepszym CSRNet).
Uzasadnienie wyboru modelu i ustawień ze źródłami: `docs/yolo_wybor.md`.

Liczba kłosów z YOLO = liczba detekcji z pewnością >= próg; próg wybierany na walidacji
(najmniejsze MAE), a dla testu brany z walidacji:

```powershell
python evaluate_yolo.py --weights outputs/<run>/weights/best.pt                    # walidacja (wybór progu)
python evaluate_yolo.py --weights outputs/<run>/weights/best.pt --split test --allow-test `
    --threshold-from outputs/<run>/eval_validation/conf_threshold.json             # tylko końcowa ocena
```

Lokalnie `evaluate_yolo.py` wymaga biblioteki `ultralytics` w `.venv` (w Colabie instaluje ją notebook).
