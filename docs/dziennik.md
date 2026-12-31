# Dziennik projektu

Jeden wpis na dzień pracy, dopisywany na koniec dnia (ok. 5 minut). Najnowszy na dole.

Szablon:

```
## RRRR-MM-DD (dzień)
- Zrobione:
- Wynik:
- Pliki: (ścieżki, commit)
- Decyzje i dlaczego:
- Problemy / pytania:
- Czas:
```

Gdzie co jest:
- `analysis/`: notebooki analiz z numerem (`01_...ipynb`). Czytają tylko CSV z predykcjami i niczego nie trenują.
- `results/analysis/`: tabele (CSV) wygenerowane przez notebooki.
- `figures/`: rysunki z analiz (PDF do pracy, PNG do slajdów).
- `outputs/`: checkpointy i wyniki treningów/ocen, tylko lokalnie i na Dysku Google (nie w Gicie).
- `outputs/figures/`: wcześniejsze rysunki z `make_figures.py`.
- Treningi na PLGrid: `docs/plgrid.md`.

Liczby do pracy i na slajdy przepisuję tylko z wygenerowanych tabel.

---

## 2026-11-23 (pon): stan projektu na start planu

(wpis odtworzony 28.11: początek pliku zginął przy zapisie z edytora)

- Zrobione: założony dziennik i foldery `analysis/`, `results/analysis/`, `figures/`.
- Stan projektu:
  - Dane: GWHD 2021 z Zenodo (v1.0, MD5 `22b4b542c9ae7e056d7fcdeae9ecaed5`), lokalnie
    `data/raw/zenodo/gwhd_2021.zip`. Oficjalny podział GWC 2021: train 3657, walidacja 1476, test 1382 obrazy.
  - Opis danych: `docs/dane_gwhd.md`. Pełny raport z eksperymentów do 18.11: `docs/raport_eksperymenty.md`.
  - Zbiór testowy został oceniony raz (ok. 18–22.11) dla CSRNet crop_only i geom_scale + cosine (po 3 seedy)
    oraz YOLO default i geom; zestawienie: `outputs/test_summary.csv` (1382 obrazy w każdym modelu).

### Modele (stan 23.11)

Checkpoint: `outputs/<run>/best.pt` (CSRNet) albo `outputs/<run>/weights/best.pt` (YOLO); kopie na Dysku Google.
Predykcje per obraz: `outputs/<run>/eval_<split>/predictions_<split>.csv`.

| run | metoda / wariant | seed | commit treningu | val MAE | test MAE |
|---|---|---|---|---|---|
| csrnet_crop_only | CSRNet, sam wycinek 256 | 42 | 726529d | 3,77 | 14,96 |
| csrnet_crop_only_seed43 | jw. | 43 | 96913aa | 3,99 | 15,60 |
| csrnet_crop_only_seed44 | jw. | 44 | 96913aa | 3,80 | 15,23 |
| csrnet_geom_scale_cosine | CSRNet, augm. skali + lr cosinusowy | 42 | 6913eda | 3,27 | 18,19 |
| csrnet_geom_scale_cosine_seed43 | jw. | 43 | 96913aa | 3,23 | 17,51 |
| csrnet_geom_scale_cosine_seed44 | jw. | 44 | 96913aa | 3,34 | 17,26 |
| yolo26m_default | YOLO26m, augm. domyślne Ultralytics, próg 0,22 | 42 | 8a25257 | 2,68 | 9,71 |
| yolo26m_geom | YOLO26m, augm. jak CSRNet, próg 0,19 | 42 | 8a25257 | 2,72 | 9,13 |

Pozostałe treningi z serii „jedna zmiana naraz” (tylko walidacja, seed 42): `csrnet_thesis_aug` (726529d),
`csrnet_cosine`, `csrnet_geom_scale`, `csrnet_box_kernel`, `csrnet_crop384` (212e166).

- Wynik: na teście kolejność wariantów CSRNet jest **odwrotna niż na walidacji**: geom_scale + cosine
  ok. 17,7, crop_only ok. 15,3 (walidacja: 3,28 vs 3,85). YOLO na teście ok. 9,1–9,7.
- Decyzje: foldery analiz w Gicie (małe CSV i rysunki); `outputs/` poza Gitem.

### 2026-11-23, cd.: spójność plików z predykcjami

- Zrobione: zebrane predykcje 8 modeli (walidacja i test) i sprawdzona ich spójność:
  `analysis/01_spojnosc_predykcji.ipynb` + wspólny moduł `analysis/common.py`.
- Incydent: po skopiowaniu `eval_test` z Dysku lokalne foldery 6 modeli CSRNet zostały zastąpione wersją
  z Dysku, w której nie ma `eval_validation/` (oceny walidacyjne liczyłam lokalnie). Stare foldery trafiły
  do kosza. `eval_validation/` skopiowane z kosza z powrotem; `best.pt` w koszu i obecny są bajtowo identyczne.
  Na przyszłość: kopiować tylko podfolder `eval_test/`, nie cały folder modelu.
- Wynik:
    - **wszystkie kontrole OK** dla 16 plików (8 modeli × 2 podziały): liczba wierszy, unikalne nazwy,
      te same obrazy w tej samej kolejności (kolejność wierszy oficjalnego CSV), `true_count` i domeny
      zgodne z adnotacjami z ZIP-a, poprawne `error`/`abs_error`, grupy zgodne z progami 34/54, brak NaN;
    - **ostateczna liczba obrazów testowych: 1382** (walidacja 1476), we wszystkich modelach;
    - skąd 1381: wcześniej używana kopia z Hugging Face nie miała jednego obrazu testowego (CIMMYT_1,
      `094dcc90…png`, w wydaniu z Zenodo przypisany przez poprawkę `NAME_FIXES`), więc miała 1382 − 1 = 1381.
      Liczby ze starych notatek/tekstu policzone na tamtej kopii trzeba zamienić na 1382. Dodatkowo w teście
      jest para bajtowo identycznych obrazów (Terraref_2, 0 i 1 kłos), pozostawiona, bo nie zmienia liczby
      obrazów (to dwa wiersze CSV).
- Pliki: `results/analysis/spojnosc_predykcji.csv`, `results/analysis/predykcje_validation.csv`,
  `results/analysis/predykcje_test.csv` (jeden wiersz na obraz, kolumna `pred_<model>` na model;
  z nich korzystają kolejne notebooki).
- Decyzje i dlaczego: kolejne analizy czytają zebrane tabele zamiast 16 osobnych plików, więc po
  dodaniu nowych modeli (np. ziaren YOLO) wystarczy dopisać je w `analysis/common.py: RUNS`
  i ponownie uruchomić notebook 01.

### 2026-11-23, cd.: trywialny baseline

- Zrobione: `analysis/02_baseline.ipynb`. Baseline = średnia liczba kłosów na obraz w zbiorze uczącym
  (44,76; liczona tylko z adnotacji uczących) przewidywana dla każdego obrazu. Dla porównania mediana (45),
  która daje praktycznie to samo.
- Wynik (MAE, w nawiasie: o ile procent mniejsze od baseline'u; CSRNet = średnia 3 seedów):
    - **test:** baseline 21,63; CSRNet crop_only 15,26 (−29%); CSRNet geom_scale + cosine 17,65 (−18%);
      YOLO default 9,71 (−55%); YOLO geom 9,13 (−58%);
    - **walidacja:** baseline 19,12; CSRNet crop_only 3,85 (−80%); geom_scale + cosine 3,28 (−83%);
      YOLO 2,68–2,72 (−86%).
    - Zdanie do pracy: „Na zbiorze testowym CSRNet zmniejsza błąd względem przewidywania średniej
      ze zbioru uczącego tylko o 18–29%, a YOLO o 55–58%; na walidacji wszystkie modele o 80–86%”.
    - W grupie 35–54 na teście wszystkie modele mają większe MAE niż baseline (4,84). To artefakt: stała 44,8
      leży w środku tej grupy. Główne porównanie z baseline'em = wynik łączny (uwaga dopisana w notebooku).
- Pliki: `results/analysis/baseline.csv`, `results/analysis/porownanie_z_baseline.csv`.
- Decyzje i dlaczego: baseline liczony z adnotacji uczących (nie walidacyjnych ani testowych),
  bo tylko to jest uczciwe „zgadywanie bez patrzenia na zdjęcie”. Odniesieniem procentów jest średnia
  (zgodnie z planem), a mediana jest tylko dla kontroli.

### 2026-11-23, cd.: jak YOLO liczyło detekcje

- Zrobione: sprawdzone w kodzie (`evaluate_yolo.py`, `train_yolo.py`, `outputs/yolo26m_*/args.yaml`,
  `conf_threshold.json`) i w źródłach Ultralytics 8.4.215. Kontrolnie uruchomiony `predict` na jednym obrazie
  walidacyjnym z odczytem ustawień predyktora.
- Wynik, cztery wartości do rozdziału „Metoda” (oba warianty YOLO26m):
    1. **Tryb głowicy: domyślny, czyli głowica one-to-many + zewnętrzne NMS** (`nms=None`, `end2end=False`).
       Głowicy one-to-one bez NMS (`nms=False`) nie używałyśmy.
    2. **Próg IoU w NMS: 0,5** przy liczeniu kłosów (domyślna wartość Ultralytics dla `predict`; w kodzie nie
       podawałyśmy `--iou`). Przy mAP i walidacji w trakcie treningu (wybór `best.pt`) Ultralytics używa
       domyślnego **0,7** (wartość dla `val`).
    3. **Rozmiar wejścia `imgsz` = 1024** (trening, liczenie i mAP).
    4. **Próg pewności do liczenia: 0,22 (default) i 0,19 (geom)**, wybrany na walidacji (najmniejsze MAE,
       siatka 0,05–0,95 co 0,01) i użyty bez zmian na teście. Predykcje zapisywane od pewności 0,001,
       `max_det` = 1000; jedna klasa, więc `agnostic_nms` nie ma znaczenia.
- Obserwacja (jeden obraz, tylko kontrolnie, nie wynik): w trybie `nms=False` przy tych samych progach
  liczba kłosów zmienia się o 1–3 (25 kłosów: default 23 vs 22, geom 26 vs 23).
- Pliki: zmieniony `evaluate_yolo.py`. Od teraz `conf_threshold.json` zapisuje faktyczne `iou`, `nms`
  i `head_end2end` zamiast `null`. Dotychczasowe wyniki się nie zmieniają.
- Do rozważenia (opcjonalnie, tylko na walidacji): ocena w trybie bez NMS (`nms=False`), bo NMS może
  usuwać prawdziwe, nachodzące na siebie kłosy w gęstych łanach. Na teście wolno by to sprawdzić
  dopiero po wyborze trybu na walidacji.

### 2026-11-23, cd.: drugie ziarno YOLO geom (przygotowanie)

- Zrobione: konfiguracja `configs/colab_yolo26m_geom_seed43.yaml`. Różni się od `colab_yolo26m_geom.yaml`
  wyłącznie polami `seed: 43` i `run_name: yolo26m_geom_seed43` (sprawdzone porównaniem plików).
- Reguła zapisana przed treningiem:
    - trening w Colabie (`notebooks/colab_train_yolo.ipynb`, `ULTRALYTICS_VERSION = "8.4.215"`, jak w seed 42);
    - `best.pt` według fitness Ultralytics na walidacji; próg pewności do liczenia dobierany na walidacji
      tego treningu (najmniejsze MAE, siatka 0,05–0,95);
    - **bez oceny na teście**, dopóki nie będzie kompletu ziaren (wtedy jedna ocena testowa wszystkich naraz);
    - wynik raportowany jako średnia ± odchylenie z ziaren, bez wybierania „najlepszego ziarna”.
- Do uzupełnienia po treningu: sprzęt (GPU z `versions.txt`), czas, liczba epok (wczesne zatrzymanie),
  wynik walidacyjny (MAE, RMSE, mAP) i wybrany próg.
- Odłożony pomysł: ocena YOLO bez NMS (`nms=False`), opis w notatkach z 23.11, wyżej.

### 2026-11-23, cd.: krzywe uczenia CSRNet (czy niedotrenowany?)

- Zrobione: `analysis/03_krzywe_uczenia_csrnet.ipynb`. MAE walidacyjne (co 2 epoki) i strata treningowa,
  crop_only i geom_scale + cosine po 3 seedy; trend w oknach po 10 epok i nachylenie z epok 41–60.
- Wynik:
    - crop_only (stały lr): średnie MAE wal. w oknach 31–40 i 51–60 prawie równe (4,69 vs 4,64), duże skoki
      między ocenami. Średnia seedów spada w 4 ostatnich ocenach (6,1 → 4,1), strata treningowa nadal maleje
      (ok. −2% / 10 epok). Wynik niejednoznaczny: możliwe lekkie niedotrenowanie, schowane w szumie.
    - geom_scale + cosine: powolny spadek do końca (4,01 → 3,65), ale lr w końcówce prawie zero, więc
      wypłaszczenie (3,5–3,8) wymusza harmonogram. Z krzywych nie da się rozstrzygnąć, czy więcej epok pomoże.
    - Zdanie do pracy: „Krzywe uczenia nie wskazują na wyraźne niedotrenowanie: po ok. 30 epokach błąd
      walidacyjny zmienia się w granicach wahań między ocenami, a możliwy zysk z dłuższego treningu jest
      rzędu dziesiątych części kłosa, mały wobec różnicy między walidacją (ok. 3–4) a testem (ok. 15–18)”.
- Pliki: `figures/krzywe_uczenia_csrnet.{pdf,png}`, `results/analysis/krzywe_uczenia_trend.csv`.
- Decyzja na piątek (do potwierdzenia):
    - priorytet GPU: ziarna YOLO;
    - jeśli „poprawiony” CSRNet, to jeden czysty eksperyment: geom_scale + cosine na 120 epok
      (jedyna zmiana: liczba epok, harmonogram cosinusowy rozciągnięty na 120), wybór tylko na walidacji;
    - większy wycinek odpada, bo crop384 nie pomógł na walidacji (3,94 vs 3,77).
    - Uwaga: walidacja źle przewidziała kolejność wariantów na teście, więc nawet lepszy wynik walidacyjny
      nie gwarantuje poprawy na teście.

### 2026-11-23, cd.: czy walidację da się „naprawić”? (notatka do Dyskusji)

- Sprawdzone (na gotowych predykcjach): czy inne miary walidacyjne przewidziałyby kolejność wariantów
  CSRNet na teście (test: crop_only 15,26 < geom_scale + cosine 17,65).
    - MAE zbalansowane po grupach (średnia z 3 grup): wal. 12,62 vs 6,14, czyli **nadal wskazuje geom** (źle);
    - MAE uśrednione po domenach: wal. 8,55 vs 4,97, czyli **nadal geom** (źle);
    - średni błąd względny na obraz (rMAE): wal. 14,5% vs 15,3%, czyli wskazuje crop_only, zgodnie z testem.
      **Tej miary nie wolno teraz przyjąć jako reguły wyboru**, bo znaleziona po obejrzeniu testu
      (wybór pod test = przeciek). Można ją najwyżej wspomnieć w Dyskusji jako obserwację.
- Wniosek: dla tego testu kolejności nie da się już uczciwie „naprawić”. Przyczyna: walidacja i test to inne
  kontynenty, a walidacja ma inny rozkład liczby kłosów (78% ≤34 vs 38% >54 w teście) i większe kłosy
  (mediana ramki 88 vs 48 px). To znany problem wyboru modelu przy przesunięciu domen; w Dyskusji podać
  źródło (np. Gulrajani i Lopez-Paz, „In Search of Lost Domain Generalization”, ICLR 2021, **do sprawdzenia**).
- Na przyszłość (tylko dla nowych modeli, regułę zapisać przed treningiem): walidacja z domen wyłączonych
  ze zbioru uczącego (leave-domain-out). Wymaga jednak nowych treningów i zmienia zbiór uczący, więc
  nowe modele nie byłyby wprost porównywalne z obecnymi.

### 2026-11-23, cd.: konfiguracja CSRNet na 120 epok (reguła przed treningiem)

- Zrobione: `configs/colab_csrnet_geom_scale_cosine_ep120.yaml`. Różni się od `colab_csrnet_geom_scale_cosine.yaml`
  wyłącznie polami `epochs: 120` i `run_name` (sprawdzone porównaniem plików). Seed 42; harmonogram
  cosinusowy rozciągnięty na 120 epok; ocena walidacyjna co 2 epoki (60 ocen).
- Hipoteza: geom_scale + cosine po 60 epokach był niedotrenowany (notebook 03 nie rozstrzyga).
- **Reguła decyzji (zapisana przed treningiem, tylko walidacja)**, odniesienie: geom_scale + cosine 60 epok,
  3 seedy: najlepsze val MAE 3,28 ± 0,05, średnia z 5 ostatnich ocen 3,65 ± 0,05.
    - „Dłuższy trening pomógł”, jeśli **oba**: najlepsze val MAE < 3,18 **i** średnia z 5 ostatnich ocen < 3,55
      (czyli poniżej średniej o więcej niż 2 odchylenia między seedami). Wtedy wariant 120 epok staje się
      głównym CSRNet (i ewentualnie dostaje dodatkowe ziarna).
    - W przeciwnym razie: „brak dowodu na niedotrenowanie”. Główny CSRNet zostaje bez zmian, a wynik opisuję
      w pracy jako eksperyment.
    - Ocena na teście: raz, po podjęciu decyzji, niezależnie od wyniku (do raportu); wynik testu nie zmienia decyzji.
- Czas: na T4 ok. 13 h (2× dłużej niż 60 epok), więc kilka sesji Colaba, wznawianie od `last.pt`.
  Uruchomić po zakończeniu `yolo26m_geom_seed43`.

### 2026-11-23/24: drugie ziarno YOLO geom (wynik walidacyjny)

- Zrobione: trening `yolo26m_geom_seed43` w Colabie. Folder z Dysku był zagnieżdżony
  (`yolo26m_geom_seed43-20261123T224748Z-1-001/yolo26m_geom_seed43`), przeniesiony do `outputs/yolo26m_geom_seed43/`.
- Konfiguracja: identyczna z `yolo26m_geom` poza `seed: 43` i `run_name` (sprawdzone). Commit treningu 047803e:
  względem 8a25257 (seed 42) zmienił się tylko zapis metadanych w `evaluate_yolo.py`, kod treningu ten sam.
- Sprzęt: Tesla T4, Ultralytics 8.4.215, torch 2.14.1+cu130, Python 3.13.16 (jak seed 42).
- Czas: 6,4 h; 58 epok (wczesne zatrzymanie), `best.pt` z epoki 43.
- Wynik walidacyjny (seed 43 / seed 42):
    - próg pewności wybrany na walidacji: **0,19** / 0,19 (NMS IoU 0,5, tryb domyślny z NMS, teraz zapisane w `conf_threshold.json`);
    - MAE **2,76** / 2,72; RMSE 4,91 / 4,51; średni błąd +0,16 / +0,38;
    - grupy ≤34 / 35–54 / >54: 2,08 / 3,35 / **14,33** vs 2,15 / 3,49 / 11,04;
    - UQ_5 20,47 / 14,60; Utokyo_3 4,46 / 4,72;
    - mAP50 0,940 / 0,938; mAP50-95 0,540 / 0,527.
    - Wniosek: łączne MAE powtarzalne (różnica 0,04), ale na obrazach gęstych rozrzut między ziarnami jest duży
      (>54: 11,0 vs 14,3; UQ_5: 14,6 vs 20,5; tylko 54 i 30 obrazów). Wcześniejsza „przewaga geom na gęstych”
      nad default (13,06) mieści się w tym rozrzucie, więc nie należy jej interpretować bez kolejnych ziaren.
- Test: **nie uruchamiany** (zgodnie z regułą: po komplecie ziaren, wszystkie naraz). `analysis/common.py: RUNS`
  jeszcze bez tego modelu, bo nie ma `eval_test`.

## 2026-11-24 (wt)

### Konfiguracja augmentacji YOLO geom vs CSRNet geom_scale

- Zrobione: porównanie faktycznie użytych augmentacji (`outputs/yolo26m_*/args.yaml` i kod Ultralytics 8.4.215)
  z profilem `geom_scale` CSRNet (`src/dataset.py`). Tabela i lista różnic: `docs/yolo_wybor.md`, sekcja 3.
- Wynik: **YOLO geom jest wyrównane** z CSRNet geom_scale:
    - włączone: skala U[0,6; 1,4], odbicie poziome 0,5;
    - wyłączone: HSV, mosaic, mixup, cutmix, copy-paste;
    - oba seedy geom mają identyczne ustawienia.
      Nie da się wyrównać:
    1. obrotu o 90° (YOLO ma odbicie pionowe, więc 4 zamiast 8 orientacji);
    2. wejścia (wycinek 256 vs cały obraz 1024);
    3. pomniejszania (CSRNet bierze większy obszar, YOLO dokleja szare brzegi);
    4. reguły zostawiania kłosów przy brzegu;
    5. drobnych augmentacji albumentations (p = 0,01) w YOLO.
       `auto_augment` i `erasing` w `args.yaml` działają tylko w klasyfikacji, więc w detekcji nie mają efektu.
- Do sprawdzenia: czy w Colabie było zainstalowane albumentations (linia „albumentations:” w logu treningu).
- Pojęcia: porównanie praktyczne (każda metoda ze swoim przepisem) vs wyrównane (te same augmentacje).

## 2026-11-27 (pt)

### CSRNet geom_scale + cosine, 120 epok: wynik walidacyjny i decyzja

- Zrobione: trening `csrnet_geom_scale_cosine_ep120` w Colabie (commit ba8003d, seed 42, 120 epok, 60 ocen
  walidacyjnych). Lokalnie ocena `best.pt` na walidacji: `outputs/csrnet_geom_scale_cosine_ep120/eval_validation/`.
- **Reguła z 23.11, odniesienie: 60 epok, 3 seedy (3,28 ± 0,05 i 3,65 ± 0,05):**
    - najlepsze val MAE **2,93** (epoka 84), próg < 3,18: spełnione;
    - średnia z 5 ostatnich ocen **3,17 ± 0,05** (epoki 112–120), próg < 3,55: spełnione.
    - **Decyzja: dłuższy trening pomógł.** Wariant 120 epok staje się głównym CSRNet. Docelowo przydałyby się
      dodatkowe ziarna (teraz tylko seed 42).
- Wynik walidacyjny (120 epok vs średnia 3 seedów 60 epok):
    - MAE 2,93 vs 3,28; RMSE 5,17 vs 5,50; średni błąd −1,06 vs −0,45 (trochę więcej zaniżania);
    - porównanie par obrazów z seed 42: różnica MAE 0,34, 95% CI [0,25; 0,43]; lepszy na 55% obrazów;
    - grupy ≤34 / 35–54 / >54: **2,30** / 4,06 / 10,83 vs 2,68 / 4,22 / 11,51 (różnica >54 w granicach rozrzutu seedów);
    - zysk głównie z dużych domen i obrazów rzadkich: Usask_1 **2,97** vs 4,11, Utokyo_2 1,75 vs 2,17;
      gorzej w małych domenach NAU_1 (5,27 vs 4,64) i UQ_3 (2,90 vs 2,63);
    - maks. przewidziana liczba 145,7 (bez nasycenia, jak przy 60 epokach).
- Obserwacja (hipoteza, niesprawdzona): dłuższy trening odrabia głównie „koszt” augmentacji skali na obrazach
  rzadkich i w Usask_1 (tam geom_scale 60 epok był gorszy od crop_only), nie zmienia wyniku na gęstych.
- Zastrzeżenia:
    - 1 seed;
    - `best.pt` wybierany z 60 ocen zamiast 30, czyli większa szansa na „szczęśliwe” minimum; ale średnia
      z 5 ostatnich ocen też jest wyraźnie lepsza;
    - walidacja wcześniej źle przewidziała kolejność wariantów na teście, więc wynik testu może wyglądać inaczej.
- Test: zgodnie z regułą jedna ocena po decyzji, niezależnie od wyniku. Uruchamiam sama (komenda w czacie).
- Wniosek do krzywych (notebook 03): przy 60 epokach geom_scale + cosine **był niedotrenowany**. Pytanie
  rozstrzygnął dopiero ten eksperyment, z samych krzywych 60-epokowych nie dało się tego stwierdzić.

### 2026-11-28: plan pt 27.11, punkt 1: szybki rzut oka na trening 120 epok

- Sprawdzone pliki `outputs/csrnet_geom_scale_cosine_ep120/`:
    - historia kompletna: epoki 1–120, bez luk i bez duplikatów po wznowieniach; 60 ocen walidacyjnych co 2 epoki;
    - lr zgodny z harmonogramem cosinusowym na 120 epok (1e-5 → 5,1e-6 w 60. epoce → ok. 0 w 120.),
      czyli wznowienia nie zepsuły harmonogramu;
    - `best.pt` z epoki 84 (best_val_mae 2,93), `last.pt` z epoki 120; oba z konfiguracją 120 epok;
    - commit treningu ba8003d istnieje w repozytorium; łączny czas treningu 13,2 h (T4).
- Kopie w dwóch miejscach: Dysk Google (źródło, katalog z Colaba) i lokalnie.
- Test: nieuruchamiany. Walidację (`eval_validation/`) policzyłam wcześniej, wynik i decyzja we wpisie z 27.11.

### 2026-11-28: plan pt 27.11, punkt 2: PLGrid, logowanie i środowisko (instrukcja)

- Zrobione: instrukcja `docs/plgrid.md`, sekcja 1. Fakty z dokumentacji Cyfronetu (docs.hpc.cyfronet.pl):
    - logowanie i konto: host `athena.cyfronet.pl`; partycja `plgrid-gpu-a100` (A100 40 GB, maks. 48 h);
      konto `<grant>-gpu-a100`; komendy `hpc-grants` i `hpc-fs`;
    - przestrzeń dyskowa: `$SCRATCH` czyszczony po 30 dniach, więc dane, kod, venv i wyniki
      w `$PLG_GROUPS_STORAGE`;
    - środowisko: instalacja we własnym venv w krótkiej sesji interaktywnej na węźle GPU.
- Komendy instalacji PyTorcha celowo nie wpisałam: wybór na pytorch.org według sterownika z `nvidia-smi`;
  cel to wersja jak w Colabie (torch 2.14.1+cu130, ultralytics 8.4.215).
- Do uzupełnienia przez mnie po zalogowaniu: nazwa grantu, katalog grantu, sterownik/GPU, `env_plgrid.txt`,
  formuła podziękowania dla PLGrid (nie znaleziona w dokumentacji Cyfronetu).
- Uzupełnione 28.11: grant `plguavreasearch` (aktywny 2026-11-25 – 2027-11-24, przydział 5000 h GPU),
  konto do zadań `plguavreasearch-gpu-a100`, grupa `plgguavteam` (członkowie: ja i promotor).
  Katalog projektu: `$PLG_GROUPS_STORAGE/plgguavteam/<login>/counting-crops`. Katalog nazwany jak grant
  nie istnieje (błąd „Permission denied”), bo katalog grupy nazywa się jak grupa, nie jak grant.

### 2026-11-28: PLGrid od nowa (mało miejsca na Athenie)

- Problem: `Disk quota exceeded` przy instalacji (pamięć podręczna pip 3,1 GB w `$HOME`) i przerwany `scp` ZIP-a
  do katalogu grupy. Grant ma przydział tylko na godziny GPU, więc limit dysku grupy jest prawdopodobnie mały.
- Decyzja: wszystko robocze na `$SCRATCH/counting-crops` (kod, venv, ZIP, dane YOLO, wyniki w trakcie).
  Wyniki na stałe trzymam na laptopie i na Dysku Google, ściągane po każdym zadaniu. Dane pobiera Athena
  z Zenodo (`wget`), szybciej niż wysyłanie z laptopa. Ryzyko kasowania po 30 dniach jest akceptowalne,
  bo ZIP i venv odtwarza się skryptami, a eksperymenty kończą się 13.12.
- Zrobione: `slurm/train.sh` (uniwersalne zadanie: CSRNet/YOLO, podmiana ścieżek z konfiguracji Colaba,
  wznawianie, zapis commita i numeru zadania, ocena tylko na walidacji), `slurm/setup_env.sh` (odtworzenie
  venv; komenda PyTorcha z pliku `slurm/torch_pip.txt`), `slurm/pobierz_wyniki.ps1` (wyniki na laptopa bez
  `last.pt`), `.gitattributes` (końce linii .sh), instrukcja od nowa: `docs/plgrid.md`.
- Pamięci podręczne pip / torch / Ultralytics przekierowane na `$SCRATCH` (`PIP_CACHE_DIR`, `TORCH_HOME`,
  `YOLO_CONFIG_DIR`).
- Do zrobienia przeze mnie: sprzątanie katalogu grupy (`docs/plgrid.md`, krok 2), kroki 3–5, numer grantu
  z Portalu PLGrid, potwierdzenie formuły podziękowania.

### 2026-11-28: PLGrid od nowa (mało miejsca na Athenie)

- Może uda się usiąść na serio, we'll try hard, not everything is gonna be alright, but you are gonna make everything alright (mantra), let's go
- Numer grantu: PLG/2026/020402
- GPU i sterownik: NVIDIA A100-SXM4-40GB, sterownik 595.91.07 (CUDA do 13.2); Python 3.13.5 (moduły GCCcore/14.3.0, Python/3.13.5)
- Grant: plguavreasearch
- Wersje bibliotek: `env_plgrid.txt`
- commit każdego treningu: git_commit.txt w folderze wyników.
- ścieżka scratch: /net/tscratch/people/plgmlopusiewicz
- ścieżka cc: /net/tscratch/people/plgmlopusiewicz/counting-crops

- zrobienie srodowiska, smoke test

### 2026-11-28: brakujące ziarna YOLO na PLGrid (reguła przed startem)

(wpis odtworzony: zginął przy zapisie pliku z edytora)

- Zrobione: konfiguracje `configs/colab_yolo26m_default_seed43.yaml`, `..._default_seed44.yaml`,
  `..._geom_seed44.yaml`. Każda różni się od wariantu z seedem 42 wyłącznie polami `seed` i `run_name`
  (sprawdzone porównaniem plików). Razem z istniejącymi będą po 3 ziarna na wariant (42, 43, 44).
- `slurm/train.sh`: dane YOLO przygotowuje tylko jedno zadanie (blokada przez `mkdir`), pozostałe czekają.
- **Reguła (zapisana przed startem):**
  - każdy trening: `best.pt` według fitness Ultralytics na walidacji; próg pewności dobierany na walidacji
    tego treningu (najmniejsze MAE, siatka 0,05–0,95);
  - wynik wariantu = średnia ± odchylenie z 3 ziaren, bez wybierania „najlepszego ziarna”;
  - porównanie default vs geom: różnicę traktuję jako realną tylko wtedy, gdy jest większa niż rozrzut
    między ziarnami. W przeciwnym razie warianty są „nie do odróżnienia”, a do porównania z CSRNet idzie
    wariant główny ustalony wcześniej (default), z geom jako kontrolą;
  - test: jedna ocena wszystkich 6 modeli YOLO naraz, po zakończeniu wszystkich treningów, niezależnie od wyników.
- Sprzęt: A100 40 GB (Athena) zamiast T4 (Colab) dla seedów 42/43. Ta sama biblioteka (Ultralytics 8.4.215),
  te same ustawienia, ale inny GPU i wersja Pythona (3.13.5 vs 3.13.16), więc wyniki mogą się drobno różnić;
  odnotować w „Metodzie”.
- Uruchomione 28.11 na Athenie: zadania SLURM 3591972, 3591973 (yolo_default_s43 / s44, kolejność według `squeue`)
  i 3591974 (yolo_geom_s44); początkowo w kolejce (`PD`, Priority).
- Uwaga z tego dnia: sesja interaktywna `srun` (zadanie 3591956, `bash`) była otwarta ok. 20 min bez potrzeby
  i zużywała godziny GPU. Na przyszłość zamykać ją `exit` od razu po instalacji lub teście.
- Do uzupełnienia po zakończeniu: czasy (`sacct`), liczba epok, wyniki walidacyjne, wybrane progi.

### 2026-11-28: dodatkowe ziarna CSRNet 120 epok (reguła przed startem)

- Stan: analiza i decyzja dla 120 epok zrobione 27.11 (reguła spełniona: val MAE 2,93 < 3,18, średnia
  5 ostatnich ocen 3,17 < 3,55), więc 120 epok to główny wariant CSRNet. Brakuje ziaren 43 i 44.
- Zrobione: `configs/colab_csrnet_geom_scale_cosine_ep120_seed43.yaml` i `..._seed44.yaml`. Różnią się
  od wersji z seedem 42 wyłącznie polami `seed` i `run_name` (sprawdzone porównaniem plików).
- Jedyna zmiana względem obecnego najlepszego CSRNet (60 epok): liczba epok 60 → 120 (harmonogram
  cosinusowy rozciągnięty). Hipoteza: dłuższy trening poprawia wynik niezależnie od ziarna.
- **Reguła (przed startem):**
  - wynik wariantu = średnia ± odchylenie z 3 ziaren (42, 43, 44), każde z `best.pt` według val MAE;
  - porównanie z 60 epokami (3,28 ± 0,05): poprawa realna, jeśli różnica średnich jest większa niż
    2 odchylenia między ziarnami;
  - test: jedna ocena wszystkich 3 ziaren 120 epok naraz, po zakończeniu obu treningów, niezależnie od wyniku.
- Sprzęt: A100 (Athena) dla seedów 43/44, T4 (Colab) dla seeda 42. Odnotować w „Metodzie”.
- Szacunek czasu: na T4 13,2 h. Na Athenie konfiguracja ma nadal `num_workers: 2` (jak w Colabie, żeby nie
  zmieniać treningu), a wczytywanie danych i ocena walidacyjna idą na CPU, więc przyspieszenie może być
  niewielkie. Limit zadania 24 h; po przekroczeniu wystarczy wysłać to samo polecenie, trening się wznowi.

### 2026-11-28: inne generacje YOLO (YOLOv8m, YOLO11m), reguła przed startem

- Cel (sugestia promotora): czy przewaga detekcji nad CSRNet nie wynika tylko z nowej architektury (YOLO26, 2026)
  i która generacja YOLO najlepiej radzi sobie z wieloma małymi obiektami.
- Zrobione: `configs/colab_yolov8m_{default,geom}.yaml` i `configs/colab_yolo11m_{default,geom}.yaml`.
  Każda różni się od odpowiedniej konfiguracji YOLO26m wyłącznie polami `model` i `run_name`
  (sprawdzone porównaniem plików): te same dane, augmentacje, imgsz 1024, 80 epok / patience 15, seed 42.
- Modele (liczba parametrów policzona z plików architektury Ultralytics 8.4.215, wersja COCO, 80 klas):
  YOLOv8m (2023) 25,9 M; YOLO11m (2024) 20,1 M; YOLO26m (2026) 21,9 M (z obiema głowicami, wersja treningowa).
  Wszystkie trzy to detektory jednoetapowe bez kotwic (anchor-free), wstępnie trenowane na COCO.
- **Reguła (przed startem):**
  - każdy trening: `best.pt` według fitness Ultralytics na walidacji, próg pewności dobierany na walidacji
    (jak YOLO26);
  - na start po 1 ziarnie (seed 42), więc porównanie generacji ma charakter wstępny; różnice mniejsze
    niż rozrzut między ziarnami YOLO26 (szacunek z seedów 42/43 geom) traktuję jako nierozstrzygnięte;
  - główna metryka porównania: MAE łącznie i w grupie > 54 kłosów, osobno mAP;
  - test: jedna ocena po zakończeniu treningów, niezależnie od wyniku; wynik testu nie zmienia głównego
    modelu YOLO (YOLO26m default, ustalony wcześniej).
- Faster R-CNN: tylko jeśli zostanie dużo czasu GPU (inny kod, torchvision).
- Uwaga techniczna: wagi `yolov8m.pt` / `yolo11m.pt` pobierze sam pierwszy trening na węźle obliczeniowym
  (węzły mają dostęp do internetu, bo instalacja pip działała).

### 2026-11-28: test generalizacji „znane vs nowe pola” (przygotowanie i reguła przed startem)

- Cel: czy CSRNet traci przy przejściu na nowe pola więcej niż YOLO (wyjaśniałoby to, czemu w CSNet,
  na losowym podziale, wygrywa CSRNet, a u mnie, na nowych polach, YOLO).
- Podział: `make_split_known_fields.py` → `splits/known_fields_seed42.json`. Zbiór uczący (3657) losowo,
  osobno w każdej z 18 domen: **2926 do treningu, 731 do testu znanych pól** (ok. 20% każdej domeny), seed 42.
  Kontrola duplikatów (SHA-256 bajtów): brak identycznych obrazów w zbiorze uczącym. Walidacja i test
  oficjalne nie biorą udziału, więc domeny testowe nie trafiają do treningu.
  - Ograniczenie: obrazy GWHD to wycinki 1024 × 1024 z większych zdjęć, więc sąsiednie wycinki z jednego
    zdjęcia mogą trafić do obu części. Test znanych pól jest przez to „łatwiejszy”, ale nadal dotyczy tych
    samych sesji pomiarowych, czyli o to chodzi w in-domain.
- Kod:
  - `train.py` i `train_yolo.py`: klucz `train_indices_file` w konfiguracji (trening na podzbiorze);
  - `evaluate.py` i `evaluate_yolo.py`: `--split known_test --indices-file ...`, z blokadą, gdy obrazy
    były w treningu modelu albo model trenowano na całości;
  - `slurm/train.sh`: po walidacji automatycznie ocena na teście znanych pól.
- Konfiguracje (różnią się od wariantów głównych wyłącznie `run_name` i `train_indices_file`):
  `configs/colab_csrnet_geom_scale_cosine_ep120_known80.yaml` (główny CSRNet: geom_scale + cosine, 120 epok),
  `configs/colab_yolo26m_default_known80.yaml` (główny YOLO: YOLO26m default).
- **Reguła (przed startem):**
  - wybór epoki (CSRNet: najlepsze val MAE; YOLO: fitness) i progu pewności YOLO na oficjalnej walidacji,
    jak dotychczas;
  - ocena tych samych modeli na: (a) teście znanych pól (731 obrazów), (b) oficjalnym teście (1382, nowe pola),
    jednorazowo, po zakończeniu obu treningów, niezależnie od wyniku;
  - główna miara: **rMAE = MAE / średnia prawdziwa liczba kłosów** w danym zbiorze, oraz MAE w grupach
    ≤34 / 35–54 / >54 (rozkład liczby kłosów obu zbiorów jest inny);
  - wynik: tabela 2 × 2 (CSRNet / YOLO × znane / nowe pola) i wzrost rMAE przy przejściu ze znanych na nowe;
  - 1 ziarno na metodę; przy wolnym GPU 3 ziarna (wtedy średnia ± odchylenie).

### 2026-11-28: CSRNet z karą za liczbę w stracie (sugestia promotora), reguła przed startem

- Zrobione: `train.py`, nowy klucz konfiguracji `count_loss_weight` (λ). Strata = MSE map
  + λ · średnie |suma mapy / 100 − liczba kłosów| na wycinek. Bez klucza (λ = 0) strata jak dotąd.
  Funkcja sprawdzona na sztucznych tensorach (0 dla idealnej predykcji, 1 przy błędzie o 1 kłos,
  gradient niezerowy); bez lokalnego treningu.
- Konfiguracje: `configs/colab_csrnet_geom_scale_cosine_ep120_countloss001.yaml` (λ = 0,01) i `..._countloss01.yaml`
  (λ = 0,1). Różnią się od głównego CSRNet (geom_scale + cosine, 120 epok) wyłącznie `run_name`
  i `count_loss_weight` (sprawdzone porównaniem plików). Seed 42.
- Skala składników: MSE (mapa × 100) pod koniec treningu ok. 0,6; błąd liczby na wycinek 256 px rzędu
  1 kłosa. Przy λ = 0,01 kara stanowi ok. 1–2% straty, przy λ = 0,1 ok. 15%.
- Hipoteza: kara za liczbę zmniejszy systematyczne zaniżanie (szczególnie w gęstych łanach).
- **Reguła (przed startem):**
  - wybór λ i epoki tylko na walidacji (najlepsze val MAE i średnia z 5 ostatnich ocen), odniesienie:
    120 epok bez kary (seed 42: 2,93 i 3,17);
  - wariant z karą uznaję za lepszy, jeśli oba kryteria są niższe od odniesienia o więcej niż rozrzut między
    ziarnami (ok. 2 × 0,05); w przeciwnym razie „brak wykrywalnej poprawy”;
  - test: jednorazowo, po decyzji, niezależnie od wyniku; nie zmienia głównego modelu, jeśli reguła nie jest spełniona.
- Losowanie ważone gęstością (pkt 6 planu): **nie uruchamiam w proponowanej formie**. Grupy ≤34 / 35–54 / >54
  to tercyle zbioru uczącego, więc w treningu są już równoliczne (1236 / 1215 / 1206), a ważenie po nich nic
  by nie zmieniło. Niezbalansowana jest walidacja, nie trening. Rzadkie są dopiero obrazy > 80 kłosów
  (171 z 3657). Ewentualny wariant: ważenie w przedziałach co 20 kłosów (decyzja do podjęcia).

### 2026-11-28: plan sob. blok A: analiza 120 epok i decyzja (domknięcie)

- Krzywe: `figures/krzywe_uczenia_csrnet_ep120.{pdf,png}` (MAE wal. 120 epok vs średnia 3 seedów 60 epok,
  oraz harmonogram lr). Tabela: `results/analysis/tabela_ep60_vs_ep120.csv` (notebook 03).
- 120 epok (seed 42) vs 60 epok (średnia 3 seedów): najlepsza epoka 84 vs 40–48; MAE 2,93 vs 3,28;
  RMSE 5,17 vs 5,50; ≤34: 2,30 vs 2,68; 35–54: 4,06 vs 4,22; >54: 10,83 vs 11,51; średnia 5 ostatnich 3,17 vs 3,65.
  Odchylenie MAE między seedami 60 epok: 0,05.
- Decyzja (reguła z 23.11, sprawdzona w notebooku): **120 epok wygrywa**, bo poprawa 0,35 MAE to ok. 7 odchyleń
  między seedami. Kolejne ziarna (43, 44) już w kolejce na PLGrid (zadania 3591998, 3591999).
- Ocena testowa 120 epok (seed 42): do uruchomienia przeze mnie, jednorazowo (komenda w czacie).
- Uzupełnione 28.11: krótki test przed pełnymi zadaniami: `configs/colab_smoke_countloss.yaml` (32 obrazy, 10 epok,
  λ = 0,1; różni się od `colab_smoke.yaml` tylko `run_name` i `count_loss_weight`). Sprawdzić w logu, czy strata
  (kolumna `loss`) maleje i nie ma NaN, porównując z `colab_smoke` (λ = 0) z testu z 28.11.

### 2026-11-28: wyniki: YOLO26m default seed 43 (walidacja) i CSRNet 120 epok (jednorazowy test)

**YOLO26m default, seed 43** (PLGrid, zadanie 3591972, węzeł t0020, A100, commit b1d2dd4, Python 3.13.5,
torch 2.14.1+cu130, Ultralytics 8.4.215):
- trening: **20 epok, zatrzymany przez patience 15**, `best.pt` z **epoki 5**, czas 0,4 h (na A100 ok. 1,2 min
  na epokę zamiast ok. 7 min na T4). Fitness (mAP) wahał się wokół 0,47–0,49 i nie przekroczył wartości
  z epoki 5, więc wczesne zatrzymanie zadziałało zgodnie z ustawieniem, ale trening był dużo krótszy
  niż seed 42 (39 epok) i seedy geom (58–64);
- walidacja: próg 0,27; MAE **2,76** (seed 42: 2,68), RMSE 5,44, średni błąd +0,23; grupy 2,22 / 3,33 / 11,61;
  mAP50 0,908 / mAP50-95 0,495 (seed 42: 0,931 / 0,520);
- wniosek: liczenie powtarzalne (różnica MAE 0,08), mAP niższe; do opisania: przy patience 15 długość
  treningu zależy od ziarna (20–64 epok). Zgodnie z regułą wyniku nie poprawiam.

**CSRNet geom_scale + cosine, 120 epok, seed 42: jednorazowa ocena na teście** (po decyzji z 27.11, lokalnie):
- MAE **18,55**, RMSE 29,50, średni błąd −10,96; grupy ≤34 / 35–54 / >54: 14,37 / 14,52 / 25,34;
  poprawa względem baseline'u (21,63) tylko 14%.
- Porównanie (test): 60 epok (3 seedy) 17,65; crop_only (3 seedy) 15,26; YOLO default 9,71, geom 9,13.
  Para obrazów vs 60 epok seed 42: 120 epok **gorsze** o 0,36 MAE (95% CI [0,12; 0,60]).
- **Wniosek: poprawa na walidacji (3,28 → 2,93) nie przeniosła się na test, a wynik jest nawet trochę gorszy.**
  Kolejny przykład, że przy przesunięciu domen walidacja źle przewiduje test. Możliwe wyjaśnienie (hipoteza):
  dłuższy trening mocniej dopasowuje model do domen uczących. Do potwierdzenia na seedach 43/44 (w kolejce).
  Zgodnie z regułą decyzja (120 epok = główny CSRNet) się nie zmienia, a wynik testu raportuję.
- Największe błędy: **Terraref_1/2, obrazy z 0–15 kłosami przewidziane jako 130–320** (masowe fałszywe
  zliczenia). To samo zjawisko jest w 60 epokach (maks. predykcja 331,7). Obrazów z błędem > 50: 98 (60 epok: 77).
  Domeny KSU_1–4: MAE 27–49 (zaniżanie, gęste łany). Kandydaci do galerii i do analizy „skąd błędy”.

### 2026-11-28: dwa rysunki objaśniające (nasycenie, jądro Gaussa)

- Zrobione: `analysis/04_rysunki_objasniajace.ipynb` →
  - `figures/objasnienie_mapa_gestosci.{pdf,png}`: zdjęcie z ramkami → punkty → mapa gęstości; fragment
    384 px obrazu Arvalis_1 o typowej liczbie kłosów; 11 kłosów, suma mapy 11,00 (ten sam kod co w treningu);
  - `figures/objasnienie_nasycenie.{pdf,png}`: walidacja, crop_only vs geom_scale + cosine (seed 42).
    Maks. predykcja 108,7 vs 137,4; na 29 zdjęciach z > 100 kłosami średnio 85,8 vs 113,5 przy prawdziwych 132,1;
    MAE na nich 46,3 vs 18,8.
- Wyjaśnienia po dwa zdania (do pracy, slajdów i maila do promotora) na końcu notebooka.
- Wybór walidacji (a nie testu) do rysunku nasycenia: to zbiór, na którym wybierano modele; zjawisko widać
  też na teście (crop_only: maks. 120,9; na 75 zdjęciach > 100 kłosów średnio 80,3 przy 116,7).

### 2026-11-28: wykres rozrzutu CSRNet vs YOLO (test)

- Zrobione: `analysis/common.py`: do porównywanych modeli dodany główny CSRNet (120 epok, seed 42); notebooki 01
  i 02 uruchomione ponownie (kontrole OK; baseline: 120 epok na teście lepsze od zgadywania średniej o 14%).
  `analysis/05_rozrzut_csrnet_vs_yolo.ipynb` → `figures/rozrzut_test_csrnet_vs_yolo.{pdf,png}` (jeden wykres)
  i `figures/rozrzut_test_panele.{pdf,png}` (crop_only, 120 epok, YOLO obok siebie).
- Wynik (test, 1382 zdjęcia):
  - CSRNet 120 epok: MAE 18,55, RMSE 29,50, maks. predykcja 321,6 (3 obrazy > 200), 73% punktów pod y = x;
  - YOLO26m default: MAE 9,71, RMSE 12,72, maks. 148,0, 83% punktów pod y = x (zaniża częściej, ale mniej);
  - CSRNet crop_only: MAE 14,96, maks. 120,9, czyli sufit ok. 120 widoczny także na teście.
  - Wzory błędów CSRNet: (1) „zapaść” – 117 zdjęć z > 40 kłosami przewidzianych poniżej 15, prawie wyłącznie
    KSU_1/3/4 (110 z 117); YOLO na tych samych średnio 43,3 przy prawdziwych 59,4; (2) fałszywe zliczenia
    na zdjęciach z 0–15 kłosami (Terraref): predykcje 90–320. YOLO nie ma żadnego z tych wzorów.
- Do analizy dalej: dlaczego KSU (rozmiar kłosów? wygląd?) i Terraref (co CSRNet liczy jako kłosy).

### 2026-11-28: błąd w przedziałach liczby kłosów, decyzja o przedziałach (przed policzeniem błędów)

- Przedziały prawdziwej liczby kłosów, szerokość 20: [0, 20), [20, 40), [40, 60), [60, 80), [80, 100), [100, 120),
  oraz **≥ 120 połączone w jeden przedział**. Decyzja na podstawie samych liczebności, bez patrzenia na błędy:
  test 190 / 342 / 422 / 256 / 91 / 57 / 24 zdjęć (od 120 w górę osobno byłoby 16, 7, 1).
- Zbiór główny analizy: **test** (1382 zdjęcia, rozkład obejmuje cały zakres). Walidacja tylko pomocniczo
  i tylko przedziały z co najmniej 20 zdjęciami (walidacja: 210 / 1099 / 120 / 16 / 2 / 9 / 20).
- Miary w przedziale: n, MAE, rMAE = MAE / średnia prawdziwa liczba w przedziale, bias (średni błąd ze znakiem).
- Modele: CSRNet 120 epok (główny), CSRNet crop_only (średnia 3 seedów), YOLO26m default (główny), YOLO26m geom.

### 2026-11-28: błąd w przedziałach liczby kłosów (wynik)

- Zrobione: `analysis/06_bledy_w_przedzialach.ipynb` → `results/analysis/bledy_w_przedzialach_{test,validation}.csv`,
  `figures/bledy_w_przedzialach_test.{pdf,png}` (MAE, rMAE, bias w 7 przedziałach, 4 modele).
- Wynik (test, rMAE w przedziałach 20–39 / 40–59 / 60–79 / 80–99 / 100–119 / ≥120):
  - YOLO26m default: 23 / 19 / 17 / 15 / 16 / 21% (geom bardzo podobnie);
  - CSRNet crop_only (3 seedy): 26 / 26 / 29 / 30 / 32 / 35%;
  - CSRNet 120 epok: 34 / 36 / 39 / 29 / 17 / 21%;
  - bias przy ≥120: YOLO −28, CSRNet 120 epok −28, crop_only −47; w 0–19 CSRNet zawyża (+11 do +15), YOLO ok. +1–3.
- **Odpowiedź na 1. pytanie referatu (zdania do pracy/slajdu):**
  - „Błąd względny YOLO jest prawie stały (ok. 15–23%) w całym zakresie od 20 kłosów, więc nie ma progu,
    od którego zaczyna rosnąć; rośnie tylko błąd bezwzględny, proporcjonalnie do liczby kłosów.”
  - „CSRNet bez augmentacji skali traci tym więcej, im gęstszy łan (rMAE z 26% do 35%), co wynika z sufitu
    predykcji; z augmentacją skali i dłuższym treningiem błąd na najgęstszych zdjęciach spada do poziomu YOLO.”
  - „Wszystkie modele coraz mocniej zaniżają liczbę kłosów w gęstych łanach (ok. −28 kłosów przy ≥120).”
  - „Najwyższy błąd względny CSRNet 120 epok przypada na 20–79 kłosów i wynika głównie z domen KSU
    (efekt pola, nie gęstości).”
- Ograniczenie: przedziały pokrywają się z domenami (≥120: 17/24 zdjęć to UQ_8; 40–99: dużo KSU, UQ_10),
  więc wpływ liczby kłosów i pola się mieszają → następny punkt: analiza domen.

### 2026-11-28: wykres Blanda–Altmana (test)

- Zrobione: `analysis/07_bland_altman.ipynb` → `figures/bland_altman_test.{pdf,png}`,
  `results/analysis/bland_altman_test.csv` (bias, granice zgodności ±1,96 SD, nachylenie trendu z przedziałem
  bootstrap). Modele: CSRNet crop_only (seed 42), CSRNet 120 epok, YOLO26m default.
- Wynik (test, 1382 zdjęcia):

  | model | bias | granice zgodności | szerokość | nachylenie [95% CI] |
  |---|---|---|---|---|
  | CSRNet crop_only | −9,7 | [−44,7; 25,4] | 70 | −0,38 [−0,41; −0,35] |
  | CSRNet 120 epok | −11,0 | [−64,7; 42,8] | 107 | +0,07 [−0,03; 0,19] |
  | YOLO26m default | −8,3 | [−27,2; 10,7] | 38 | −0,15 [−0,17; −0,13] |

- Wnioski:
  - wszystkie modele średnio zaniżają (bias −8 do −11);
  - YOLO ma prawie 2–3× węższe granice zgodności, więc dużo lepsza zgodność pojedynczych zdjęć;
  - **crop_only: wyraźny bias proporcjonalny** (każde 10 kłosów więcej → ok. 3,8 kłosa większe zaniżenie),
    czyli sufit;
  - YOLO: słabszy, ale istotny bias proporcjonalny (ok. 1,5 kłosa na 10);
  - CSRNet 120 epok: brak trendu (CI obejmuje 0), ale ogromny rozrzut w obie strony. Skośna dolna krawędź
    chmury (różnica ≈ −2 · średnia) to zdjęcia z predykcją ≈ 0 (zapaść KSU); punkty wysoko nad zerem
    przy małej średniej to fałszywe zliczenia (Terraref).
- Uwaga metodyczna: granice ±1,96 SD zakładają rozkład różnic zbliżony do normalnego. Zawierają 95–96% zdjęć,
  ale rozkład CSRNet ma długie ogony (pojedyncze zdjęcia do +322).

### 2026-11-28: domeny testowe: które pola są najtrudniejsze (wynik)

- Zrobione: `analysis/08_domeny.ipynb` → `results/analysis/domeny_test.csv` (18 domen: n, średnia liczba kłosów,
  kraj, faza rozwoju, mediana rozmiaru kłosa względem zbioru uczącego, MAE/rMAE/bias trzech modeli),
  `figures/domeny_test_rmae.{pdf,png}` (rMAE, domeny posortowane według średniej liczby kłosów).
- Najtrudniejsze i najłatwiejsze (rMAE):
  - CSRNet 120 epok: najtrudniejsze Terraref_2 145%, Terraref_1 106%, KSU_1 77% (KSU_4 76%, KSU_3 69%);
    najłatwiejsze NAU_2 6%, NAU_3 7%, CIMMYT_2 8%;
  - YOLO26m default: najtrudniejsze Terraref_2 77%, Terraref_1 47%, Ukyoto_1 31%; najłatwiejsze NAU_2 5%,
    UQ_7 6%, NAU_3 6%;
  - CSRNet crop_only (3 seedy): najtrudniejsze Terraref_2 114%, Terraref_1 68%, KSU_4 43%; najłatwiejsze NAU_3 7%,
    UQ_7 8%, NAU_2 9%.
- **Trudne ≠ gęste.** Korelacja rang rMAE z gęstością domeny: −0,16 (CSRNet 120), −0,05 (crop_only),
  −0,32 (YOLO), czyli brak dodatniego związku. Najgęstsze domeny (UQ_8, 118 kłosów; UQ_9, UQ_10) mają rMAE ok. 13–18%,
  a najtrudniejsze są **najrzadsze** (Terraref, 12–23 kłosy: fałszywe zliczenia, zawyżanie +11 do +15 u CSRNet)
  oraz średnio gęste KSU (53–64 kłosy: zaniżanie u CSRNet 120 o 27–49).
- Rozmiar kłosa: w prawie wszystkich domenach testowych kłosy są mniejsze niż w zbiorze uczącym (0,52–1,07 × mediany
  70 px), ale nie tłumaczy to trudności (korelacja rang ok. ±0,1–0,2; UQ_11 ma najmniejsze kłosy i jest łatwe).
- **Wpływ augmentacji skali według domen** (CSRNet 120 epok vs crop_only): wyraźnie lepiej w gęstych domenach
  australijskich (UQ_8: 18 vs 31%, UQ_10: 13 vs 31%, UQ_11: 12 vs 28%, UQ_9: 14 vs 26%), wyraźnie gorzej w KSU
  (51–77 vs 33–43%) i Terraref (106–145 vs 68–114%). To tłumaczy, czemu na teście warianty CSRNet zamieniły się
  kolejnością: zysk w UQ nie równoważy strat w KSU i Terraref (ponad 600 zdjęć).
- Co jeszcze może wyróżniać trudne domeny (hipotezy do galerii): Terraref (USA, Arizona) – mało kłosów, dużo tła,
  które CSRNet bierze za kłosy; KSU (USA, Kansas; post-flowering/filling) – wygląd kłosów inny niż w treningu
  (do sprawdzenia na zdjęciach), przez co CSRNet „zapada się” do ~0, a YOLO tylko lekko zaniża.

### 2026-11-28: rozmiar kłosów w domenach a błąd (wynik)

- Zrobione: `analysis/09_rozmiar_klosow.ipynb` → `results/analysis/rozmiar_klosow_domeny.csv` (szerokość, wysokość, pole,
  wydłużenie, √pola per domena, train i test), `figures/rozmiar_klosow_domeny.{pdf,png}` (wykresy pudełkowe,
  train vs test, z zakresem augmentacji skali), `figures/rozmiar_vs_blad.{pdf,png}` (rozmiar względny vs bias i rMAE).
- Wynik:
  - mediana rozmiaru kłosa: train **70 px** (IQR 57–87), test **48 px**; w teście 37% kłosów jest mniejszych niż
    0,6 × mediany train (dolna granica augmentacji skali), w treningu 6%. Kłosy w nowych polach są wyraźnie mniejsze
    (wyżej robione zdjęcia albo inna odmiana);
  - mniejsze kłosy niż w treningu ma 17 z 18 domen testowych (0,52–0,88 ×); jedynie ARC_1 ma 1,07 ×;
  - KSU: 0,70–0,83 × (w środku zakresu augmentacji); Terraref: 0,59–0,64 ×; UQ: 0,52–0,68 ×;
  - **rozmiar nie tłumaczy błędu**: korelacja rang rozmiar ~ bias / rMAE ≤ |0,28| dla wszystkich modeli.
    UQ i Terraref mają podobnie małe kłosy, a UQ jest łatwe (rMAE 12–18%), Terraref najtrudniejsze.
    KSU, gdzie CSRNet 120 epok zaniża najbardziej, ma kłosy średniej wielkości.
- Wniosek do „skąd zaniżanie”: sama skala obiektów nie jest główną przyczyną. Trudne domeny różnią się czymś
  innym (wygląd kłosów i tła, faza rozwoju, oświetlenie), do sprawdzenia na zdjęciach (galeria błędów).
  Uwaga: augmentacja skali sięga tylko do ok. 42 px (0,6 × 70), a mediany UQ/Terraref są blisko tej granicy,
  część kłosów testowych jest poniżej zakresu widzianego w treningu.

### 2026-11-28: bootstrap w parach (test)

- Zrobione: `analysis/10_bootstrap.ipynb` → `results/analysis/bootstrap_pary_test.csv`. Różnica MAE (model A − model B)
  na tych samych zdjęciach, 95% przedziały z 10 000 losowań (ziarno 0), dwa warianty: po zdjęciach i po domenach
  (bootstrap klastrowy, 18 pól), całość i grupy ≤34 / 35–54 / >54. Dla wariantów z 3 seedami: średni błąd z seedów.
- Wynik (różnica MAE [95% CI], **po domenach**; * = przedział bez zera):
  - CSRNet 120 epok − YOLO default: **+8,84 [+3,24; +14,91] ***, w każdej grupie istotna
    (≤34 +7,75*, 35–54 +5,96*, >54 +12,17 [+1,78; +23,26]*);
  - CSRNet crop_only (3 seedy) − YOLO default: **+5,55 [+3,32; +7,90] ***, w każdej grupie istotna (>54: +9,99*);
  - CSRNet 120 epok − crop_only: +3,29 [−1,97; +8,33], **nieistotna po domenach** (po zdjęciach istotna [+2,51; +4,12]);
    ≤34 i 35–54 istotne, >54 nie;
  - YOLO default − geom: +0,58 [−0,20; +1,57], nieistotna po domenach (po zdjęciach istotna).
- Wnioski:
  - **przewaga YOLO nad CSRNet jest istotna** w obu wariantach i w każdej grupie liczby kłosów, także przy
    losowaniu całych pól;
  - różnice między wariantami CSRNet i między wariantami YOLO są istotne „po zdjęciach”, ale znikają „po domenach”,
    czyli zależą od tego, które pola trafiły do testu;
  - przedziały po domenach są 3–7× szersze, bo zdjęcia z jednego pola nie są niezależne.
- Ograniczenie: bootstrap mierzy niepewność wynikającą z doboru zdjęć/pól, nie z losowości treningu
  (YOLO i CSRNet 120 epok mają po 1 seedzie na teście). Rozrzut między seedami dojdzie z PLGrid.

### 2026-11-28: zapis map i detekcji, GAME i ujemna masa, lektura Bouthillier 2021

**Skrypt zapisujący mapy i detekcje:** `save_predictions.py`. Te same wagi i ten sam sposób predykcji co
w ocenie, zapisane pełniej:
- CSRNet: mapa 128 × 128 przewidziana i referencyjna, w kłosach (`eval_<split>/maps_<split>.npz`);
- YOLO: wszystkie ramki xyxy i pewności od 0,001, plus próg z walidacji (`eval_<split>/detections_<split>.npz`).
- Skrypt sam porównuje sumy map i liczby detekcji z `predictions_<split>.csv`. Test wymaga `--allow-test`.
- Walidacja (uruchomione lokalnie):
  - `outputs/csrnet_geom_scale_cosine_ep120/eval_validation/maps_validation.npz`: maks. różnica sumy mapy vs CSV
    0,0000, GT 0,0000;
  - `outputs/yolo26m_default/eval_validation/detections_validation.npz`: próg 0,22, 0 obrazów z inną liczbą niż w CSV.
- Test: do uruchomienia przeze mnie (komenda w czacie). Nie jest to nowa ocena (patrz „Sprawdź się”).

**GAME i ujemna masa:** `analysis/11_game_ujemna_masa.ipynb` (na razie walidacja; po zapisie map testowych
zmienić `SPLIT = "test"`) → `results/analysis/game_validation.csv`, `results/analysis/ujemna_masa_validation.csv`.
- Prawda w kratce = liczba środków ramek z adnotacji (te same punkty dla obu metod); CSRNet = suma mapy w kratce;
  YOLO = liczba środków ramek ≥ progu.
- Walidacja (CSRNet 120 epok / YOLO default):

  | | CSRNet | YOLO | CSRNet / YOLO |
  |---|---|---|---|
  | GAME(0) = MAE | 2,93 | 2,68 | 1,09 |
  | GAME(1), 2 × 2 | 4,01 | 3,51 | 1,14 |
  | GAME(2), 4 × 4 | 6,65 | 4,76 | 1,40 |
  | GAME(3), 8 × 8 | 11,36 | 6,68 | 1,70 |

- Wniosek: przy dokładniejszej siatce przewaga YOLO rośnie (z 1,09× do 1,70×). GAME(3)/GAME(0): CSRNet 3,9×,
  YOLO 2,5×, czyli u CSRNet część dobrej sumy wynika ze **znoszenia się błędów** w różnych miejscach zdjęcia.
  Zastrzeżenie: plamka mapy (σ = 10 px) może częściowo przechodzić przez granicę kratki (kratki 128 px przy L = 3),
  co lekko zawyża GAME CSRNet; przy tej skali efekt jest mały, ale do opisania.
- Ujemna masa CSRNet (walidacja): średnio 0,075 kłosa na zdjęcie (mediana 0,061, maks. 1,65 w Utokyo_3),
  łącznie 0,26% masy dodatniej, czyli **pomijalna**; nie tłumaczy zaniżania.

**Lektura Bouthillier i in. 2021 [23]:** notatka w `docs/lektury.md`. Najważniejsze: największym źródłem zmienności
wyniku jest dobór danych, a nie seed. Zalecenia: losować wiele źródeł zmienności, nie porównywać samych średnich,
używać ponownego losowania (bootstrap). Uzasadnia 3 seedy i bootstrap po domenach. Przed cytowaniem przeczytać
samodzielnie (sekcja 2.2 i zakończenie).
- Uzupełnione 28.11: zapis map/detekcji testowych przeniesiony do Colaba (lokalnie zacinał laptopa):
  `notebooks/colab_save_predictions.ipynb`; `save_predictions.py` dostał opcję `--outputs` (folder modeli na Dysku)
  i pomija porównanie z CSV, gdy pliku nie ma (CSRNet 120 epok oceniany lokalnie; porównanie po pobraniu).

### 2026-11-28: GAME i ujemna masa na teście

- Pliki z Colaba (`maps_test.npz` CSRNet 120 epok, `detections_test.npz` YOLO default) sprawdzone: sumy map
  identyczne z oceną testową (maks. różnica 0,0; GT 0,0), liczby detekcji YOLO przy progu 0,22 identyczne na 1382/1382.
- `analysis/11_game_ujemna_masa.ipynb` z `SPLIT = "test"` → `results/analysis/game_test.csv`, `ujemna_masa_test.csv`.

  | test | CSRNet 120 epok | YOLO default | CSRNet / YOLO |
  |---|---|---|---|
  | GAME(0) = MAE | 18,55 | 9,71 | 1,91 |
  | GAME(1), 2 × 2 | 20,51 | 11,40 | 1,80 |
  | GAME(2), 4 × 4 | 23,07 | 13,63 | 1,69 |
  | GAME(3), 8 × 8 | 28,22 | 16,73 | 1,69 |

- Wnioski:
  - YOLO jest lepsze na każdym poziomie siatki, ok. 1,7–1,9 × mniejszy błąd;
  - inaczej niż na walidacji, na teście przyrost GAME(3)/GAME(0) jest u CSRNet mniejszy (1,52) niż u YOLO (1,72).
    Duże błędy CSRNet na teście dotyczą całych zdjęć (zapaść w KSU, fałszywe zliczenia w Terraref), więc
    nie znoszą się w obrębie zdjęcia, a drobniejsza siatka niewiele do nich dodaje. U YOLO część błędów
    położenia znosi się przy liczeniu na całym zdjęciu;
  - na walidacji (zdjęcia „łatwe” dla CSRNet) było odwrotnie: dobra suma CSRNet częściowo wynikała ze znoszenia się błędów.
- Ujemna masa CSRNet na teście: średnio 0,198 kłosa na zdjęcie (mediana 0,107, maks. 3,83 w CIMMYT_1), łącznie 0,52%
  masy dodatniej. Większa niż na walidacji (0,26%), ale nadal **pomijalna**: nie tłumaczy zaniżania o ok. 11 kłosów.

### 2026-11-28: galeria najpoważniejszych pomyłek (test)

- Zrobione: `analysis/12_galeria_bledow.ipynb` (z zapisanych map i detekcji, bez ponownego uruchamiania modeli) →
  `figures/galeria_{najgorsze_csrnet,najgorsze_yolo,dobre,terraref}.{pdf,png}`, lista zdjęć z pustą kolumną
  na moje obserwacje: `results/analysis/galeria_wybor.csv`. Reguła wyboru przed oglądaniem: po 5 najgorszych
  na model (maks. 2 z jednej domeny), 2 dobre dla obu (≥ 40 kłosów), 6 najgorszych z Terraref dla CSRNet.
- Wybrane zdjęcia: CSRNet: Terraref #298 (0 kłosów → 321,6), #445 (6 → 269), #454 (0 → 223), #328 (2 → 157),
  KSU_1 #570 (95 → 0,0); YOLO: UQ_8 #26 (149 → 92), UQ_9 #58 (143 → 89), KSU_2 #651 (110 → 57),
  Terraref_2 #430 (4 → 56), #433 (0 → 47); dobre: NAU_2 #1165 (43; CSRNet 43,2, YOLO 43), UQ_11 #275 (46; 45,2 / 46).
- **Terraref:** MAE / RMSE CSRNet: Terraref_1 24,8 / 44,1, Terraref_2 17,4 / 41,6 (16 + 4 zdjęć z błędem > 50).
  Najgorsze zdjęcia mają 0–15 kłosów i są **wyraźnie jaśniejsze** niż typowe w Terraref (średnia jasność
  158–206 vs mediana domeny 120), czyli prześwietlone, jasna spękana gleba w pełnym słońcu.
  Znany duplikat Terraref_2 (#526 i #530; plan podawał inne numery: 98 i 1142) **nie jest** katastrofą
  (adnotacje 1 i 0, CSRNet 2,3, YOLO 1).
- Moje obserwacje do porównania z obserwacjami czatu (czat, ocena wzrokowa):
  - Terraref (#298, #454, #328, #445): CSRNet pokrywa plamkami **teksturę gleby** (grudki, pęknięcia
    w ostrym słońcu), a nie liście ani kłosy. YOLO też zaznacza grudki gleby, ale kilkanaście–kilkadziesiąt
    zamiast kilkuset;
  - KSU_1 #570: gęste, zielone, lekko nieostre kłosy podobne kolorem do liści. Mapa CSRNet **całkowicie pusta**
    (0 kłosów przy 95), YOLO znajduje 84;
  - UQ_8 #26, UQ_9 #58: bardzo gęste, dojrzałe, nachodzące na siebie kłosy (widoczna rama kwadratu pomiarowego).
    Obie metody zaniżają o ok. 30–55. Ramki z adnotacji nachodzą na siebie, więc zasłanianie i rozdzielanie
    sąsiadów to wspólny problem;
  - KSU_2 #651: zielone kłosy wśród liści, część małych/częściowo widocznych. Obie metody pomijają ich dużo
    (YOLO 57, CSRNet 30 przy 110);
  - Terraref_2 #433: ciemne zdjęcie w cieniu, plamy słońca na glebie. YOLO zaznacza 47 małych ramek na jasnych
    plamach, CSRNet 21.
- Wniosek do „skąd błędy”: zawyżanie CSRNet (i w mniejszym stopniu YOLO) w Terraref to liczenie **tła o fakturze
  podobnej do kłosów** przy prawie pustych kadrach. Zapaść CSRNet w KSU to brak reakcji na zielone, słabo
  kontrastowe kłosy. Zaniżanie w najgęstszych łanach dotyczy obu metod (nachodzenie kłosów).

### 2026-11-28: trzy hipotezy zaniżania i kalibracja liniowa CSRNet

- Zrobione: `analysis/13_hipotezy_kalibracja.ipynb` → `results/analysis/hipotezy_zanizania.csv`,
  `results/analysis/kalibracja_csrnet.csv`, `figures/hipoteza_h3_nachylenie.{pdf,png}`.
- **H1, rozmiar kłosów: nie wspierają.** Korelacja rang rozmiar ~ bias (18 domen): CSRNet 120 epok −0,28
  (kierunek przeciwny do hipotezy), crop_only +0,09, YOLO +0,01.
- **H2, zasłanianie (YOLO, dopasowanie ramek IoU ≥ 0,5; „zasłonięty” = IoU z inną ramką GT ≥ 0,3): wspierają
  częściowo, mały wkład.** Na zdjęciach z ≥ 100 kłosami YOLO pomija 41% kłosów zasłoniętych vs 31% niezasłoniętych
  (na całym teście 43% vs 32%), więc zasłonięte gubi częściej. Ale takich kłosów jest tylko 2–3%, więc nie
  tłumaczą większości zaniżania. Uwaga: „pominięte” obejmuje też ramki znalezione, ale przesunięte (IoU < 0,5),
  więc odsetki są zawyżone. Dla CSRNet (brak ramek) tej hipotezy nie da się sprawdzić tą metodą.
- **H3, ciągnięcie do średniej: wspierają mocno.** Nachylenie prostej predykcja vs prawda [95% CI]:
  - test: YOLO 0,82 [0,80; 0,84], CSRNet 120 epok 0,59 [0,52; 0,64], crop_only 0,55 [0,52; 0,58];
  - test bez KSU i Terraref: YOLO 0,82, CSRNet 120 epok 0,85, crop_only 0,66;
  - walidacja: YOLO 0,85, CSRNet 120 epok 0,89, crop_only 0,65.
  Wszystkie < 1, czyli zaniżanie rośnie z liczbą kłosów u wszystkich modeli, najmocniej u crop_only (sufit).
  Przy 100 kłosach nachylenie 0,82 oznacza ok. 18 kłosów „brakujące” ponad wyraz wolny.
  Możliwe przyczyny (do Dyskusji): strata MSE, rozkład treningu (średnio 45 kłosów na obraz) i małe wycinki 256 px
  w treningu CSRNet; nie rozstrzygam ich tutaj.
- **Kalibracja liniowa CSRNet** (dopasowana na walidacji, zastosowana na teście; walidacja ma tylko 54 zdjęcia > 54):
  - CSRNet 120 epok: y = 1,036·ŷ → MAE 18,55 → 18,23 (efekt minimalny; > 54: 25,3 → 24,4; ≤ 34: 14,4 → 14,7);
  - crop_only: y = 1,082·ŷ → MAE 14,96 → **13,38**, > 54: 22,5 → 18,7, ale ≤ 34: 10,7 → 11,4;
    y = 1,318·ŷ − 8,13 → MAE 13,36, > 54: 16,3, ≤ 34: 13,0.
  - Wniosek: kalibracja poprawia gęste zdjęcia kosztem rzadkich i niewiele zmienia w modelu z augmentacją skali.
    Przewagi YOLO (9,7) nie znosi. Analiza dodatkowa (porównanie wyrównane), nie zmienia modeli głównych.

### 2026-11-28: zestawienie wpływu augmentacji

- Zrobione: `analysis/14_augmentacja.ipynb` → `results/analysis/augmentacja_walidacja.csv`,
  `augmentacja_test.csv`, `augmentacja_domeny_test.csv`, `figures/augmentacja_domeny.{pdf,png}`.
- **CSRNet, walidacja (jedna zmiana naraz względem crop_only, MAE / MAE > 54):**
  crop_only (3 ziarna) 3,85 / 31,1; thesis_aug 3,91 / 32,0; **geom_scale 3,13 / 12,3**; cosine 4,19 / 34,0;
  crop384 3,94 / 30,3; box_kernel 4,26 / 29,2; geom_scale + cosine (3 ziarna) 3,28 / 11,5.
  Na walidacji pomaga tylko augmentacja geometryczna ze skalą, i to prawie wyłącznie na gęstych zdjęciach
  (> 54: 31 → 12). Cosinus sam nie pomaga (lepsza stabilność ostatnich epok: ost. 5 ocen 4,25 vs 4,64).
- **Test (średnia ± sd z 3 ziaren):** crop_only 15,26 ± 0,32; geom_scale + cosine 17,65 ± 0,48; 120 epok 18,55
  (1 ziarno). Pogorszenie dotyczy zdjęć ≤ 34 (10,3 → 15,2) i 35–54 (10,6 → 13,4); w > 54 bez zmiany (23,2 → 23,2).
  YOLO: default 9,71, geom 9,13 (po 1 ziarnie na teście; na walidacji 2,72 vs 2,74 z 2 ziaren).
- **Domeny testowe, CSRNet ΔMAE (geom_scale + cosine − crop_only, 3 pary ziaren):**
  - pomaga we wszystkich 3 parach: UQ_8 −16,1, UQ_10 −14,5, UQ_9 −11,4, UQ_11 −9,0 (gęste łany UQ), drobnie
    CIMMYT_2, NAU_2, ARC_1;
  - szkodzi we wszystkich 3 parach: KSU_1 +15,4, KSU_3 +14,1, KSU_4 +14,0, KSU_2 +6,3, Terraref_1 +11,5,
    Terraref_2 +4,9, UQ_7 +5,6, Ukyoto_1 +3,4;
  - rozrzut między ziarnami jest mały w porównaniu ze zmianami, więc kierunek nie jest przypadkiem ziarna.
- **Związek z rozmiarem kłosów (środa): nie potwierdzony.** Korelacja rang rozmiar ~ ΔMAE CSRNet = +0,37: domeny
  z najmniejszymi kłosami (UQ_11, UQ_8, UQ_10, 0,52–0,59×) zyskują najwięcej, mimo że leżą poniżej zakresu skali
  0,6–1,4. Szkoda w KSU (0,70–0,83×) i Terraref (0,59–0,64×) pasuje raczej do wcześniejszych obserwacji: zapaść
  na zielonych kłosach KSU i fałszywe kłosy na jasnej glebie Terraref. Augmentacja pomaga tam, gdzie problemem
  był „sufit” na gęstych zdjęciach (UQ), a szkodzi na rzadkich/nietypowych domenach.
- YOLO geom − default (1 ziarno): pomaga w KSU_4 −5,6, KSU_3 −4,5, ARC_1 −2,1, Ukyoto_1 −2,1; lekko szkodzi
  w Terraref_2 +1,9, UQ_8 +1,2. Korelacja z rozmiarem −0,65 (pomaga przy większych kłosach). Zmiany są
  kilkukrotnie mniejsze niż u CSRNet, a warianty YOLO różnią się też mozaiką i HSV, więc to nie ta sama interwencja.
- Zastrzeżenia: na teście geom_scale + cosine to dwie zmiany naraz (osobny punkt planu); YOLO na teście po jednym
  ziarnie (ziarna 43/44 z PLGrid dojdą).

### 2026-11-28: protokół pracy CSNet (Li i in. 2024) [sprawdzone 22.11, wpis uzupełniony]

- Źródło: Li Y. i in. (2024), CSNet, Plant Phenomics 6, 0236, doi:10.34133/plantphenomics.0236.
- Podział GWHD 2021 u nich: **losowy 80/10/10** (5206 / 651 / 652 obrazów), obrazy przeskalowane do **512×512**.
  Ich test pochodzi więc z tych samych pól co trening („znane pola”). U mnie: oficjalny podział GWC 2021,
  domeny testowe rozłączne z treningowymi („nowe pola”), pełna rozdzielczość 1024×1024.
- Ich wyniki: CSRNet MAE 5,88, YOLOv8 8,96 (odwrotna kolejność niż u mnie: YOLO26m 9,71, CSRNet 15,26–18,55).
- Wniosek: liczb nie da się wprost porównać; inne pytanie badawcze (dopasowanie do znanych pól vs przenoszenie
  na nowe pola), inna rozdzielczość i inne implementacje. To nie jest błąd CSNet, tylko inny protokół.
- Bezpośrednio sprawdzi to eksperyment known80 (PLGrid, zadania 3592042/3592043): CSRNet i YOLO na znanych
  polach (80/20 w domenach treningowych) vs nowe pola, tabela 2×2 rMAE.
- Do Dyskusji (szkic zdania): „Li i in. [14] uzyskali dla CSRNet MAE 5,88, niższe niż YOLOv8 (8,96), jednak na
  losowym podziale 80/10/10 i obrazach 512×512, w którym zdjęcia testowe pochodzą z pól obecnych w treningu.
  W niniejszej pracy test obejmuje wyłącznie pola nieobecne w treningu, co mierzy także przenoszenie modelu
  na nowe warunki i tłumaczy, dlaczego wyników nie można porównywać wprost.”

### 2026-11-28: kamień milowy: `results/analysis/podsumowanie.md`

- Zrobione: jeden plik ze wszystkimi analizami (notebooki 01–14 i sprawdzenia bez notebooka): po co, tabela/rysunek
  i jak go czytać, wniosek w 1–2 zdaniach (szkic do przeredagowania), odpowiedź „kiedy, gdzie, dlaczego” w 3 zdaniach,
  zadania w toku na PLGrid z regułami, lista otwartych sprawdzeń i lista rzeczy do zapisania w pracy.
- Do zrobienia przeze mnie: przeczytać i przeredagować wnioski własnymi słowami; to szkic rozdziału „Wyniki” i źródło slajdów.

### 2026-11-28: rozdzielenie efektu augmentacji skali i cosinusa (reguła przed użyciem testu)

- Stan: są checkpointy z serii „jedna zmiana naraz” (seed 42, 60 epok): `csrnet_geom_scale` (augmentacja
  geom_scale, stały lr) i `csrnet_cosine` (bez augmentacji, lr cosinusowy). Razem z `csrnet_crop_only` i
  `csrnet_geom_scale_cosine` (seed 42) daje to pełny układ 2 × 2: augmentacja (nie/tak) × harmonogram (stały/cosinus).
- **Użycie testu: analiza po fakcie (post hoc)**, jednorazowa ocena `csrnet_geom_scale` i `csrnet_cosine` na teście.
  Wyniki niczego nie wybierają: modele główne (CSRNet 120 epok, YOLO26m default) się nie zmieniają, a w pracy
  analiza jest opisana jako dodatkowa, wykonana po obejrzeniu wyników testu innych wariantów.
- Co raportuję (ustalone przed oceną): MAE łącznie, w grupach ≤34 / 35–54 / >54 i w rodzinach domen KSU, UQ,
  Terraref, pozostałe; efekt augmentacji = średnia z (geom_scale − crop_only) i (geom_scale+cos − cosine), efekt
  cosinusa = średnia z (cosine − crop_only) i (geom_scale+cos − geom_scale), interakcja = różnica tych różnic.
  Wszystko seed 42 (dla cosine i geom_scale jest tylko ten). Za szum przyjmuję rozrzut ziaren na teście
  (sd 0,32 crop_only, 0,48 geom_scale+cos): efekt mniejszy niż ok. 1 kłos MAE łącznie traktuję jako nierozstrzygnięty.
- Notebook: `analysis/15_augmentacja_vs_cosinus.ipynb` (walidacja od razu, test po ocenie).

### 2026-11-29: rozdzielenie augmentacji i cosinusa: wynik częściowy (test `csrnet_geom_scale`)

- Ocena testowa `csrnet_geom_scale` (Colab, jednorazowa, post hoc zgodnie z regułą z 28.11); pliki w
  `outputs/csrnet_geom_scale/eval_test/`. **`csrnet_cosine` na teście jeszcze brak** (nie było go w pobranych plikach).
- Test, seed 42 (MAE łącznie / KSU / UQ / Terraref / pozostałe):
  crop_only 14,96 / 22,4 / 20,4 / 15,9 / 6,1; **geom_scale 17,13** / 33,9 / 9,9 / 23,3 / 6,1;
  geom_scale+cos 18,19 / 34,4 / 12,0 / 25,2 / 6,6.
- Augmentacja przy stałym lr (geom_scale − crop_only): **+2,17 MAE**, 95% CI po zdjęciach [1,47; 2,88],
  po domenach [−2,42; 6,30] (nieistotne po polach). KSU +11,5, Terraref +7,5, UQ −10,5, pozostałe 0.
- Cosinus przy augmentacji (geom_scale+cos − geom_scale): **+1,07 MAE**, CI po zdjęciach [0,88; 1,26],
  po domenach [0,27; 1,89]; mały, ale spójny (UQ +2,1, Terraref +1,8, KSU +0,4).
- Wniosek wstępny: większość pogorszenia na teście (2,2 z 3,2 kłosa) daje sama augmentacja skali, z tym samym wzorem
  w domenach co w notebooku 14 (zysk w UQ, strata w KSU i Terraref). Cosinus dokłada ok. 1 kłos. Efektu cosinusa
  bez augmentacji i interakcji nie da się policzyć bez `csrnet_cosine`.
- Obrazy z błędem > 50: crop_only 28, geom_scale 71, geom_scale+cos 77; maks. predykcja 120,9 / 299,4 / 331,7,
  czyli fałszywe zliczenia w Terraref pojawiają się już z samą augmentacją.

### 2026-11-29: rozdzielenie augmentacji i cosinusa: wynik pełny (2 × 2)

- Ocena testowa `csrnet_cosine` (Colab, jednorazowa, post hoc); `analysis/15_augmentacja_vs_cosinus.ipynb` →
  `results/analysis/aug_vs_cos_{validation,test}.csv`, `aug_vs_cos_efekty.csv`.
- Test, seed 42, MAE (łącznie / KSU / UQ / Terraref / pozostałe):

  | | stały lr | cosinus |
  |---|---|---|
  | bez augmentacji | 14,96 (22,4 / 20,4 / 15,9 / 6,1) | 16,49 (20,8 / 23,4 / 21,0 / 7,2) |
  | geom_scale | 17,13 (33,9 / 9,9 / 23,3 / 6,1) | 18,19 (34,4 / 12,0 / 25,2 / 6,6) |

- Efekty na teście (95% CI po zdjęciach; po domenach):
  - **augmentacja: +1,94** [1,23; 2,64]; po domenach [−2,67; 6,09], czyli zależy od pól: UQ −10,9, KSU +12,5,
    Terraref +5,8, pozostałe −0,3;
  - **cosinus: +1,30** [1,08; 1,51]; po domenach [0,18; 2,60], czyli mniejszy, ale spójny w polach
    (Terraref +3,5, UQ +2,6, pozostałe +0,8, KSU −0,6);
  - interakcja: −0,46 [−0,74; −0,19]; po domenach [−1,94; 0,88], czyli praktycznie brak (efekty się sumują).
  - Na walidacji: augmentacja −0,78 (prawie całość w > 54: −19), cosinus +0,28, interakcja −0,28.
- **Wniosek:** pogorszenie wariantu geom_scale + cos względem crop_only na teście (+3,2) to suma dwóch efektów:
  augmentacji skali (ok. +1,9; zysk w gęstych UQ, duża strata w KSU i Terraref) i cosinusa (ok. +1,3; szkodzi
  prawie wszędzie). Cosinus nie pomógł ani na walidacji (+0,28), ani na teście. Do głównego wariantu trafił, bo
  dawał stabilniejsze ostatnie epoki (sd 5 ostatnich ocen 0,12 vs 0,85), a nie niższe MAE; do opisania w pracy.
- Zastrzeżenia: jedno ziarno na komórkę (rozrzut ziaren na teście sd 0,3–0,5, więc oba efekty to kilka odchyleń);
  analiza po fakcie, nie zmienia modeli głównych.
- Obrazy z błędem > 50: crop_only 28, cosine 45, geom_scale 71, geom_scale+cos 77; maks. predykcja 120,9 / 158,7 /
  299,4 / 331,7.

### 2026-11-29: tabela kosztu, zestawienie skali, mail do promotora

- **Koszt:** `results/analysis/koszt_trening.csv` (czasy z `history.csv` / `results.csv`), skrypt `measure_cost.py`
  (parametry, GFLOPs, czas wnioskowania na 100 zdjęciach walidacyjnych 1024×1024, batch 1, ten sam GPU).
  - parametry: CSRNet 16,26 M (frontend VGG16 7,64 M); YOLO26m 20,35 M po złączeniu warstw (21,77 M treningowy, 1 klasa);
  - GFLOPs przy 1024×1024: CSRNet ok. 866, YOLO26m ok. 175 (Ultralytics: 68,1 przy 640 px, × 2,56 = 174);
  - trening na T4: CSRNet 6,3–7,0 h / 60 epok (13,2 h / 120), YOLO26m 4,8–6,4 h (39–64 epoki);
  - czas wnioskowania: **do zmierzenia na T4 w Colabie** (test skryptu na GTX 1050 Ti: CSRNet ok. 410 ms, YOLO ok. 125 ms sieć).
  - Wniosek (szkic): lepszy wynik YOLO nie kosztuje więcej obliczeń (ok. 5× mniej operacji na zdjęcie, podobny czas treningu).
- **Skala:** GWHD trening 44,8 kłosa na obraz (maks. 129), test 48,8 (maks. 190), mediana √pola ramki 70 / 48 px.
  ShanghaiTech A 501,4 (maks. 3139), B 123,6 (maks. 578) z MCNN [2] – podane z pamięci czatu, **do sprawdzenia w Tabeli 1**
  (strona CVF zwróciła 403). Tabela: `results/analysis/podsumowanie.md`, sekcja 16c.
- **Mail do promotora:** szkic w czacie (29.11), do wysłania przeze mnie z rysunkami `objasnienie_nasycenie.png`
  i `objasnienie_mapa_gestosci.png`.

### 2026-11-29: czas wnioskowania (T4)

- `measure_cost.py` w Colabie (Tesla T4; 100 zdjęć walidacyjnych 1024×1024, batch 1, 10 zdjęć rozgrzewki) →
  `results/analysis/koszt_pomiar.csv`.
- CSRNet 120 epok: **170,8 ms** na zdjęcie (sd 1,7; 5,9 zdjęcia/s), 866 GFLOPs, 16,26 M parametrów;
  YOLO26m default: **62,2 ms** (sd 0,8; 16,1 zdjęcia/s), w tym przygotowanie 9,0 / sieć 51,2 / NMS 1,5 ms; 175 GFLOPs, 20,35 M parametrów.
- Wniosek: YOLO liczy ok. 2,7× szybciej i wykonuje ok. 5× mniej operacji; lepszy wynik YOLO nie kosztuje więcej obliczeń.
  Tabela: `results/analysis/podsumowanie.md`, sekcja 16b.

### 2026-11-29: wyniki z PLGrid (12 treningów): walidacja i reguły zapisane przed startem

- Pobrane z Atheny (`slurm/pobierz_wyniki.ps1`, bez `last.pt`): YOLO26m default s44, geom s44 (s43 default był pobrany
  wcześniej); CSRNet 120 epok s43, s44; YOLOv8m i YOLO11m (default, geom); known80 (CSRNet 120 epok, YOLO26m default);
  countloss λ = 0,01 i 0,1. Wszystkie zadania `COMPLETED` (kod 0:0); duplikaty 3592099/3592100 anulowane.
- Kontrole: CSRNet 120/120 epok, bez duplikatów epok po wznowieniach; commity bez niezacommitowanych zmian
  (b1d2dd4, 2f48a6f, 475c58a). Między nimi a commitami treningów z Colaba kod treningu różni się tylko
  fragmentami włączanymi kluczami `count_loss_weight` i `train_indices_file`, więc przy ich braku trening jest taki sam.
  Sprzęt: A100 40 GB (Python 3.13.5) zamiast T4 (3.13.16); ta sama biblioteka (torch 2.14.1+cu130, Ultralytics 8.4.215).
  Czas na A100: CSRNet 120 epok ok. 3,5 h (T4: 13,2 h), YOLO 0,5–1,2 h.

**CSRNet 120 epok, 3 ziarna (reguła: poprawa realna, jeśli różnica średnich > 2 sd między ziarnami)**
- najlepsze val MAE: 2,930 / 2,941 / 2,954 → **2,942 ± 0,012** (60 epok: 3,280 ± 0,052); różnica 0,34, czyli ok. 7 sd:
  **reguła spełniona, potwierdzona na 3 ziarnach**; średnia 5 ostatnich ocen 3,161 ± 0,043 (60 epok: 3,645 ± 0,047);
  MAE > 54: 9,86 ± 0,84; najlepsze epoki 84 / 88 / 94.

**YOLO26m, 3 ziarna na wariant (reguła: default vs geom realne tylko, gdy różnica > rozrzut ziaren)**
- default: MAE 2,685 / 2,761 / 2,549 → **2,665 ± 0,107**; > 54: 11,05 ± 2,34; mAP50-95 0,510 ± 0,013; progi 0,22 / 0,27 / 0,20;
- geom: MAE 2,717 / 2,755 / 2,605 → **2,692 ± 0,078**; > 54: 12,69 ± 1,65; mAP50-95 **0,533 ± 0,007**; progi 0,19 / 0,19 / 0,18;
- wniosek: w liczeniu (MAE) warianty **nie do odróżnienia** (różnica 0,03, rozrzut ok. 0,1), więc zgodnie z regułą główny
  YOLO to nadal default, a geom jest kontrolą. W mAP50-95 geom jest wyżej o ok. 0,02 przy rozrzucie ok. 0,01 (raportowane
  osobno, nie zmienia wyboru, bo zadaniem jest liczenie).
- długość treningu zależy od ziarna i sprzętu (patience 15): default 39 / 20 / 35 epok, geom 64 / 58 / 65.

**Generacje YOLO (1 ziarno, wynik wstępny; odniesienie: rozrzut ziaren YOLO26m ok. 0,1 MAE)**
- MAE / > 54 / mAP50-95: YOLOv8m default 2,70 / 12,1 / 0,516; geom 2,79 / 16,4 / 0,518;
  YOLO11m default 3,06 / 11,1 / 0,507; geom 3,02 / 18,1 / 0,519; YOLO26m (3 ziarna) default 2,67 / 11,0 / 0,510; geom 2,69 / 12,7 / 0,533.
- wniosek wstępny: YOLOv8m ≈ YOLO26m (różnica w granicach rozrzutu); YOLO11m gorszy o ok. 0,35–0,4 MAE (ok. 3–4 rozrzuty ziaren).
  Nowsza generacja nie oznacza lepszego liczenia; przewaga detekcji nad CSRNet nie wynika z samej architektury YOLO26
  (do potwierdzenia na teście). W > 54 rozrzut jest duży (1 ziarno, 54 zdjęcia), bez wniosków.

**Kara za liczbę (reguła: lepsza, jeśli oba kryteria niższe od 120 epok seed 42, 2,93 i 3,17, o > 0,1)**
- λ = 0,01: najlepsze val MAE 2,991, średnia 5 ostatnich 3,401 → oba **gorsze**;
- λ = 0,1: 2,877 (−0,05, poniżej progu 0,1) i 3,487 (+0,32, gorzej) → **reguła niespełniona**;
- **wniosek: brak wykrywalnej poprawy.** Kara nie zmniejszyła też zaniżania (bias −1,18 / −1,26 vs −1,06; > 54: 10,7 / 10,4
  vs 9,3–10,8 dla trzech ziaren bez kary), a końcówka treningu jest mniej stabilna. Główny CSRNet bez zmian.

**Znane vs nowe pola (known80, trening na 80% zbioru uczącego)**
- walidacja (oficjalna): CSRNet 3,03 (pełny trening 2,94), YOLO 3,14 (pełny 2,67; tylko 23 epoki, wczesne zatrzymanie);
- **test znanych pól** (731 zdjęć z domen uczących, nieużytych w treningu; średnio 44,8 kłosa):
  CSRNet MAE **3,28** (rMAE **7,3%**, bias −0,22; ≤34 / 35–54 / > 54: 1,97 / 3,43 / 4,49),
  YOLO MAE **4,30** (rMAE **9,6%**, bias **+3,15**; 2,40 / 4,83 / 5,73).
- **wstępnie: na znanych polach CSRNet jest dokładniejszy od YOLO** (odwrotnie niż na nowych polach), zgodnie z wynikiem
  CSNet na losowym podziale. YOLO na znanych polach zawyża o ok. 3 kłosy: próg pewności dobierany (zgodnie z regułą) na
  oficjalnej walidacji, czyli na innych polach, nie pasuje do pól treningowych. Pełna tabela 2 × 2 (z oficjalnym testem)
  po ocenie testowej.

**Ocena testowa (decyzja z 29.11: dopiero po komplecie zadań; komplet jest)**: `slurm/test.sh` (jedno zadanie na
Athenie, 14 modeli: 4 ziarna YOLO26m, 2 ziarna CSRNet 120 epok, 4 × YOLOv8m/11m, 2 × known80, 2 × countloss),
pobranie samych `eval_test` przez `slurm/pobierz_eval_test.ps1`. Wynik testu nie zmienia żadnej z powyższych decyzji.

### 2026-11-29: trzecia wartość kary za liczbę, λ = 1,0 (reguła przed startem)

- Zrobione: `configs/colab_csrnet_geom_scale_cosine_ep120_countloss1.yaml` (różni się od głównego CSRNet 120 epok
  wyłącznie `run_name` i `count_loss_weight: 1.0`; sprawdzone porównaniem plików).
- Po co: λ = 0,01 i 0,1 nie dały poprawy, ale przy λ = 0,1 kara to tylko ok. 8% straty pod koniec treningu
  (strata 0,63 vs 0,58 bez kary). λ = 1,0 (kara ok. połowa straty) sprawdza silny koniec skali; razem siatka 0 / 0,01 / 0,1 / 1.
- **Reguła (przed startem, jak dla pozostałych λ):** wybór tylko na walidacji; wariant z karą jest lepszy, jeśli najlepsze val MAE
  i średnia 5 ostatnich ocen są niższe od odniesienia (120 epok bez kary; teraz 3 ziarna: 2,942 ± 0,012 i 3,161 ± 0,043)
  o więcej niż 0,1. Jeśli żadna z trzech λ tego nie spełnia: „brak wykrywalnej poprawy z karą za liczbę”.
  Gdyby spełniało kilka λ, wybieram tę z najniższą średnią 5 ostatnich ocen. Test: jednorazowo dla wszystkich trzech λ,
  razem z pozostałymi modelami, niezależnie od wyniku; 1 ziarno.
- Ocena testowa pozostałych modeli przesunięta (decyzja: jedna ocena wszystkich po zakończeniu tego treningu).

### 2026-11-30: jednorazowa ocena testowa kompletu modeli i ponowna analiza całości

- Test: zadanie SLURM 3595761 (`slurm/test.sh`, commit d45e35b, A100), po zakończeniu treningu λ = 1 (zależność `afterok`).
  Ocenione raz: YOLO26m default s43/s44, geom s43/s44; CSRNet 120 epok s43/s44; YOLOv8m i YOLO11m (default, geom);
  known80 (CSRNet, YOLO); kara λ = 0,01 / 0,1 / 1. Pobrane `eval_test` (`slurm/pobierz_eval_test.ps1`) oprócz λ = 1
  (do pobrania). Kontrola: wszystkie pliki mają te same 1382 zdjęcia, liczby referencyjne i domeny.
- **λ = 1 (reguła z 29.11):** najlepsze val MAE 2,964, średnia 5 ostatnich 3,456 (sd 0,15) vs odniesienie 2,942 / 3,161 →
  **reguła niespełniona** dla wszystkich trzech λ: „brak wykrywalnej poprawy z karą za liczbę”.
- Kod analiz: `analysis/common.py` (lista wszystkich modeli `ALL_RUNS`, do analiz trafiają te z predykcjami walidacyjnymi
  i testowymi); notebooki 01, 02 przeliczone; 03 z krzywymi 120 epok dla 3 ziaren; 14 z YOLO na 3 ziarnach;
  nowy `analysis/16_komplet_modeli.ipynb` (tabela wszystkich wariantów, odporność wniosków na ziarna, bootstrap ze średnich
  z ziaren, generacje YOLO, kara, known80 2 × 2, domeny z ziarnami). Notebooki 04–13 i 15 analizują reprezentantów z seedem 42
  i ich pliki wejściowe się nie zmieniły, więc nie przeliczałam ich ponownie; ich wnioski sprawdza notebook 16.
- Wyniki (test, średnia ± sd z 3 ziaren): CSRNet 120 epok 17,73 ± 0,77; YOLO26m default 9,77 ± 1,33 (geom 9,65 ± 0,46);
  CSRNet crop_only 15,26 ± 0,32, 60 epok 17,65 ± 0,48. Różnica CSRNet 120 − YOLO default +7,96, CI po domenach [+3,06; +13,25].
  YOLOv8m 11,52 / 11,35, YOLO11m 12,87 / 11,84; kara λ = 0,01 / 0,1: 18,99 / 17,92; known80: CSRNet 18,33, YOLO 11,81.
- Nowe ustalenia: (1) 120 vs 60 epok na teście bez różnicy (+0,08; wcześniejsze „gorzej” było cechą seeda 42);
  (2) korelacja rang walidacja–test między wariantami CSRNet −0,82, YOLO +0,89; (3) known80: rMAE znane / nowe pola
  CSRNet 7,3% / 37,6%, YOLO 9,6% / 24,2% (wzrost 5,1 × vs 2,5 ×); (4) w 7 domenach (KSU, Terraref, Ukyoto_1) CSRNet gorszy we
  wszystkich ziarnach, w pozostałych 11 równy (MAE 7,13 vs 7,49; obserwacja po fakcie); (5) YOLO26m lepszy od v8m (+1,7) i 11m
  (+2,2–3,1) na teście, ale każda generacja YOLO lepsza od CSRNet; (6) wzory błędów z seeda 42 (zapaść KSU, fałszywe zliczenia
  Terraref, nachylenie < 1, szerokie granice Blanda–Altmana) powtarzają się na wszystkich ziarnach; (7) rozrzut ziaren na teście
  dużo większy niż na walidacji (YOLO sd 1,33 vs 0,11, głównie KSU); (8) YOLO geom vs default: odwrotny wzór domen niż w CSRNet.
- Dokumenty: `docs/raport_eksperymenty.md` sekcja 13 (komplet eksperymentów, reguł, decyzji i wyników), nowa wersja
  `results/analysis/podsumowanie.md` (stara: `podsumowanie_wersja_2026-11-29.md`).

### 2026-11-30: kara za liczbę λ = 1 na teście

- Pobrane `eval_test` (zadanie 3595761, commit d45e35b); notebooki 01 (kontrole OK), 02 i 16 przeliczone.
- Test: MAE **16,74**, bias −12,69; ≤34 / 35–54 / >54: 10,16 / 14,05 / 24,34 (bez kary, 3 ziarna: 17,73 ± 0,77; 13,95 / 14,05 / 23,90;
  bias −9,92). Różnica −0,99, 95% CI po zdjęciach [−1,46; −0,55], po domenach [−2,87; +0,61] (nieistotne). Zapaść KSU 104 zdjęcia
  (bez kary 80–117), fałszywe zliczenia 8 (13–17), maks. predykcja 189.
- Interpretacja: silna kara zmniejsza masę mapy wszędzie: mniej fałszywych zliczeń na prawie pustych zdjęciach Terraref, ale
  większe zaniżanie; hipoteza „kara zmniejszy zaniżanie w gęstych łanach” nie potwierdzona (> 54 bez poprawy).
- Decyzja bez zmian: reguła walidacyjna niespełniona dla wszystkich λ; λ = 1 nie zostaje modelem głównym (wybór po teście = przeciek;
  1 ziarno; różnica ok. 1,3 sd rozrzutu ziaren). Do pracy jako wynik eksperymentu z karą.

### 2026-11-30: czym różnią się pola, w których YOLO wygrywa (analiza po fakcie)

- Zrobione: `analysis/17_domeny_yolo_vs_csrnet.ipynb` → `results/analysis/domeny_cechy_{obrazu,korelacje,wewnatrz}.csv`,
  `cechy_zdjec.csv`, `figures/domeny_cechy_vs_przewaga`, `domeny_cechy_grupy`, `domeny_wycinki_ostrosc` (PDF i PNG).
  Cechy zdjęć (512 px): jasność, kontrast, prześwietlenie, nasycenie, ExG, ostrość (wariancja laplasjanu), ExG i jasność kłos − tło;
  1382 zdjęcia testowe i 655 uczących. Przewaga YOLO = rMAE CSRNet − rMAE YOLO (3 ziarna). Grupy (7 vs 11) wybrane po teście.
- Wynik: **ostrość** rozdziela grupy całkowicie (mediany 164–630 vs 1621–3929; ρ = −0,61); wycinki potwierdzają miękkie zdjęcia
  w KSU, Terraref i Ukyoto_1. Gęstość, rozmiar kłosa, jasność, kraj, faza rozwoju i odległość od treningu nie odróżniają grup.
  Miękkie zdjęcia są też w 7 domenach uczących, więc samo rozmycie nie jest „nieznane”.
- Dwa mechanizmy: KSU / Ukyoto_1: zielone kłosy (ExG 0,19–0,31 vs 0,14 w treningu); w KSU bardziej rozmyte zdjęcia i kłosy
  bardziej zielone od tła → silniejsza zapaść CSRNet (ρ = 0,46 / −0,42; YOLO 0,20 / −0,22). Terraref: prześwietlona gleba
  (4,6% / 21% pikseli > 235); jaśniejsze zdjęcia → więcej fałszywych zliczeń CSRNet (ρ = 0,57; YOLO 0,23).
- Hipoteza do Dyskusji: CSRNet opiera gęstość na drobnej teksturze kłosa; YOLO na kształcie obiektu. Propozycja testu bez użycia
  zbioru testowego: sztuczne rozmycie zdjęć walidacyjnych.
- Dokumenty: `podsumowanie.md` (sekcja 10a, wnioski A.2 i 24), raport (13.5 pkt 2 i 9, nowa 13.10). Przy okazji poprawione zdania
  o karze za liczbę (λ = 1 na teście lepsza o ok. 1 kłos, nieistotnie, kosztem zaniżania).

### 2026-12-05: analizy uzupełniające A1–A7 i rysunki C1–C4 (post hoc, bez treningu)

- Bezpieczeństwo (potwierdzone 5.12): wyciekły klucz SSH `laptop-athena` usunięty z Portalu PLGrid i z `authorized_keys`, pliki usunięte z repo
  (wpisane do `.gitignore`); nowy klucz `laptop-athena2` poza repozytorium (`~/.ssh`), wpis w `~/.ssh/config`.
- Kod: `blur_test.py` (predykcje na rozmytej walidacji; kontrola σ = 0 zgodna z oceną co do 0,0000), `nms_free_eval.py` (YOLO26 bez NMS,
  głowica one-to-one potwierdzona), `notebooks/colab_extra_analyses.ipynb` (A1, A6, mapy CSRNet s43/s44), `analysis/18_analizy_uzupelniajace.ipynb`,
  `analysis/19_rysunki_dodatkowe.ipynb`; wspólny styl rysunków w `analysis/common.py` i `make_figures.py` (bez tytułów wewnątrz, stałe kolory).
- **A2:** żadne kryterium walidacyjne (po domenach, po grupach, najgorsza domena, ważenie grupami testu) nie przewiduje kolejności wariantów
  CSRNet na teście (ρ od −0,48 do −0,71); dla YOLO najlepsze zwykłe MAE (+0,89).
- **A3:** wycinki treningowe crop_only: p99 = 8 kłosów, maks. 17; okna 256 px na UQ_5: mediana 8, 43% powyżej p99 → potwierdza nasycenie.
- **A4:** fałszywe zliczenia w Terraref to plamki (108 ze 130 z komórek ≥ 0,01), nie tło; próg na mapie z walidacji = 0. Seed 42 (43/44 po Colabie).
- **A5:** ≥ 100 kłosów (81 zdjęć): CSRNet − YOLO +0,45, CI po domenach [−3,77; +6,29]: porównywalne.
- **A7 (zmienia wniosek):** known80 z progiem YOLO dobranym krzyżowo na znanych polach: YOLO rMAE 7,2% (bias +0,18) vs CSRNet 7,3%.
  Na znanych polach metody są równe; przewaga CSRNet wynikała z progu YOLO z innych pól. Poprawione: podsumowanie (A.4, 20, 23, 24, 27),
  raport (13.5 pkt 4, 13.8, nowa 13.11).
- **Rysunki:** C1 „ramka czy mapa” (NAU_2 #1165: adnotacje 43, YOLO 43, CSRNet 43,3), C3 augmentacja z wierszem geom_scale, C4 przykładowe zdjęcia
  (bez kłosów, najgęstsze 190, prześwietlone, ciemne, nieostre, trzy fazy), C2 wszystkie rysunki przegenerowane we wspólnym stylu.
- Do zrobienia: A1 i A6 (Colab, ok. 2 h), A4 dla ziaren 43/44.

### 2026-12-06: eksperymenty uzupełniające B1–B4 na PLGrid (reguły przed startem)

Wszystkie po obejrzeniu wyników testu, więc w pracy jako **eksperymenty uzupełniające (post hoc)**; model główny
(CSRNet geom_scale + cosine, 120 epok) się nie zmienia. Każdy różni się od niego jedną zmianą (sprawdzone porównaniem plików).

- **B1, s = 1000** (`configs/colab_csrnet_geom_scale_cosine_ep120_scale1000.yaml`, `density_scale: 1000`): pytanie z pracy Li i in.
- **B2, wycinek 512** (`..._crop512.yaml`, `crop_size: 512`; przy skali 0,6 obszar 853 px): pytanie z 3.8.
- **B3, augmentacja odpornościowa** (`..._robust.yaml`, `_robust_seed43`, `_robust_seed44`; nowy profil `geom_scale_robust` w `src/dataset.py`):
  geom_scale + rozmycie Gaussa (p 0,4; σ U[0,5; 2,5] px), rozmycie ruchu (p 0,2; 5–11 px), zieleń (p 0,3), prześwietlenie (p 0,3;
  × U[1,2; 1,8]), JPEG (p 0,3; jakość 30–80); mapa gęstości bez zmian. Celowane w przyczyny błędów z notebooka 17. 3 ziarna.
- **B4, strata DM-Count** (`..._dmcount.yaml`, `loss: dmcount`; `src/dm_count.py`): ta sama sieć i ocena, zamiast MSE map rozmytych Gaussem
  strata liczby + 0,1 · OT (Sinkhorn, ε = 10, 100 iteracji) + 0,01 · TV, na punktach adnotacji (parametry jak w pracy DM-Count).
- Kontrole kodu (bez treningu): współrzędne punktów po odbiciu i obrocie zgodne z mapą (korelacja mapy odtworzonej z punktów 0,9994–1,0);
  dotychczasowe profile dają identyczne wycinki (sprawdzone dla geom_scale); geom_scale_robust zmienia 49/53 wycinków, mapy bez zmian;
  strata DM-Count = 0 dla idealnej mapy, gradient OT przesuwa masę do punktów i usuwa tło; przejście w przód i wstecz CSRNet działa.
- **Reguła (przed startem):** odniesienie = CSRNet 120 epok, 3 ziarna (najlepsze val MAE 2,942 ± 0,012; średnia 5 ostatnich ocen
  3,161 ± 0,043). Wariant uznaję za lepszy na walidacji, jeśli oba kryteria są niższe o więcej niż 0,1; w przeciwnym razie
  „brak wykrywalnej poprawy”. Test: jednorazowo dla wszystkich (B1–B4), po zakończeniu treningów, niezależnie od wyniku; wynik testu
  opisuję jako obserwację post hoc i nie zmienia modelu głównego. Dodatkowo (bez testu): wszystkie modele B1–B4 na rozmytej walidacji
  (`blur_test.py`), szczególnie B3, bo zwykła walidacja nie zawiera miękkich zdjęć.
- B1, B2, B4 po 1 ziarnie (przy ciekawym wyniku dodatkowe ziarna z osobną regułą), B3 3 ziarna.
- Uwaga przewidywana: B3 na walidacji raczej bez zmiany (walidacja ostra), główny sprawdzian to rozmyta walidacja i test post hoc.

### 2026-12-06: wyniki A1, A6 (Colab) i B1–B4 (PLGrid); decyzje według reguł

- Pliki: z Colaba `do_pobrania.zip` (30 CSV rozmycia, 6 × bez NMS, mapy CSRNet s43/s44); z Atheny 6 treningów (commit 6adbcbf,
  zadania 3612030–3612035, 120/120 epok, bez duplikatów) z ocenami walidacyjnymi i testowymi (zadanie 3612036).
- **A1** (rozmycie walidacji): CSRNet ×7,2 przy σ = 4 (bias ≈ −MAE, mapa gaśnie), YOLO ×5,1 (bias ok. −4); przy σ = 1 obie ×1,27.
- **A6** (YOLO bez NMS): gorzej niż z NMS (wal. 2,76 vs 2,67; test 10,84 vs 9,77); H2 nie wsparta. **A4** na 3 ziarnach: próg = 0.
- **Reguły B (z 6.12):** B1 s = 1000 — niespełniona (gorzej: 3,14 / 3,48; test 19,72). **B2 wycinek 512 — spełniona** (2,64 / 2,84;
  test 14,88). B3 augmentacja odpornościowa — niespełniona na walidacji (3,34 / 3,58), ale test 13,01 ± 0,18 (najlepszy CSRNet;
  Terraref 9,7, fałszywe zliczenia ≈ 0, zapaść KSU 98 → 16). Wyniki testu jako obserwacje post hoc; model główny bez zmian.
- **B4 DM-Count v1: trening zapadł się** (od 1. epoki mapa ≈ −0,008 kłosa na zdjęcie; MAE wal. 30,05, test 48,80). Diagnoza bez treningu
  (gradienty na jednej paczce, start z wag głównego CSRNet): norma gradientu OT 11 032 vs 16 dla straty liczby, suma gradientu OT
  +320 609 (ciągnie masę w dół). Poprawka: `dm_norm_coords: true` w `src/dm_count.py` (koszt w [−1, 1], ε × (2/256)²; plan transportu
  identyczny, różnica 0,0; gradient OT 0,67). Konfiguracje `..._dmcount_v2.yaml`, `colab_smoke_dmcount_v2.yaml`.
- **Reguła B4 v2 (przed startem):** jak dla B1–B4 (oba kryteria lepsze o > 0,1 od 2,942 / 3,161); dodatkowo warunek poprawności: krótka
  próba musi dawać predykcje zróżnicowane (odchylenie > 1 kłosa), inaczej pełny trening nie rusza. Test raz, post hoc. 1 ziarno.
- **Reguła B2 dodatkowe ziarna (przed startem):** `..._crop512_seed43/44`; wynik = średnia ± sd z 3 ziaren; poprawa realna, jeśli
  różnica średnich od 2,942 jest większa niż 2 sd; test raz dla obu ziaren, post hoc. Ocena modeli B na rozmytej walidacji: `slurm/blur.sh`.

### 2026-12-06: eksperymenty uzupełniające B7, B8, B6 i sprawdzenie B10 (reguły przed startem)

Wszystkie post hoc (po obejrzeniu wyników testu); modele główne bez zmian; test raz, po treningach, niezależnie od wyniku.

- **B7, known80 ziarna 43 i 44** (`colab_csrnet_geom_scale_cosine_ep120_known80_seed43/44.yaml`, `colab_yolo26m_default_known80_seed43/44.yaml`;
  różnią się od wersji z seedem 42 tylko `seed` i `run_name`). Po co: tabela 2 × 2 (znane / nowe pola × CSRNet / YOLO) miała 1 ziarno.
  **Reguła:** wynik = średnia ± sd rMAE z 3 ziaren w każdej komórce; dla YOLO raportuję oba progi (z oficjalnej walidacji i dobrany
  krzyżowo na znanych polach, jak A7). Wniosek „na znanych polach metody równe, na nowych CSRNet traci więcej” utrzymuję, jeśli
  różnica CSRNet − YOLO na znanych polach (próg YOLO ze znanych pól) mieści się w 2 sd, a na nowych polach jest większa niż 2 sd.
- **B8, Faster R-CNN** (`configs/colab_frcnn_r50fpn_v2.yaml`; nowy kod `src/frcnn.py`, `train_frcnn.py`, `evaluate_frcnn.py`; obsługa
  w `slurm/train.sh` i `slurm/test.sh`): torchvision ResNet-50 FPN v2 (COCO), 1024 px, odbicia, SGD 0,005, 24 epoki (rozgrzewka 1 epoka
  + cosinus), AMP, NMS IoU 0,5, do 1000 detekcji. Bez wyboru epoki (ostatnia), próg do liczenia z walidacji jak dla YOLO. 1 ziarno.
  **Reguła:** wynik porównawczy (MAE łącznie i > 54, test raz); nie zmienia głównego YOLO. Kontrole kodu bez treningu: ramki po odbiciach
  zgodne z obrazem, strata i gradient poprawne (też dla zdjęcia bez kłosów), ocena zapisuje pliki w formacie YOLO.
- **B6, YOLOv8m i YOLO11m, ziarna 43 i 44** (8 konfiguracji `colab_yolov8m_{default,geom}_seed43/44.yaml`, `colab_yolo11m_...`).
  **Reguła:** wynik generacji = średnia ± sd z 3 ziaren; różnica względem YOLO26m (3 ziarna) realna, jeśli większa niż 2 sd (większe z dwóch)
  i jeśli bootstrap po domenach (średnie |błędy| z ziaren) wyklucza 0.
- **B10, przeciek wycinków w known80:** GWHD nie podaje, które zdjęcia pochodzą z jednego większego (CSV: image_name, BoxesString, domain;
  nazwy = SHA-256). Sprawdzenie z treści: `check_tile_neighbors.py` (korelacja profili krawędzi par zdjęć w domenie; para przylegająca,
  jeśli korelacja > 0,8 i wzajemnie najlepsze dopasowanie). Wynik niżej.

### 2026-12-06: B10 wynik sprawdzenia przecieku, podział po grupach; B4 v2 przerwany

- **B10, sąsiednie wycinki** (`check_tile_neighbors.py` → `results/analysis/b10_sasiednie_wycinki.csv`, `b10_pary_kandydatow.csv`):
  odniesienie (sąsiednie kolumny w jednym zdjęciu) korelacja 0,988 (5. percentyl 0,951); znalezione 2594 pary przylegających wycinków
  (mediana korelacji 0,964) w 12 z 18 domen uczących (brak w Arvalis_10–12, NMBU_1–2, ULiège: pojedyncze zdjęcia). Sprawdzone wzrokowo
  (sklejone krawędzie, także pary tuż nad progiem 0,8): obraz przechodzi płynnie przez szew. **Podział known80 rozdziela 848 par;
  562 z 731 zdjęć testu znanych pól (77%) ma przylegający wycinek w treningu.** Test znanych pól był w dużej mierze przeciekiem
  (zbyt optymistyczny dla obu metod).
- Poprawka: `make_split_known_fields_groups.py` → `splits/known_fields_groups_seed42.json`: 80/20 w każdej domenie po grupach
  przylegających wycinków (union-find; największa grupa 8 zdjęć): train 2905, known_test 752 (20,6%), **0 rozdzielonych par**.
  Konfiguracje `..._known80g.yaml` (+ `_seed43/44`) dla CSRNet 120 epok i YOLO26m default (różnią się od known80 tylko `train_indices_file`,
  `run_name`, `seed`).
- **Reguła B10 (przed startem):** 3 ziarna obu metod; tabela 2 × 2 rMAE (znane bez przecieku / nowe pola) ze średnią ± sd; YOLO z oboma
  progami (oficjalna walidacja i krzyżowo na znanych polach). Porównanie z known80 z przeciekiem (B7) pokaże, ile przeciek zaniżał błąd.
  Test oficjalny raz, post hoc.
- **B4 DM-Count v2 przerwany zgodnie z regułą:** krótka próba `colab_smoke_dmcount_v2`: predykcje −0,054 ± 0,003 (zapadnięte), podczas gdy
  zwykły CSRNet (MSE) w takiej samej próbie (`outputs/smoke`) przewidywał 23,9 ± 8,0. Normalizacja kosztu OT nie wystarczyła; prawdopodobna
  dodatkowa przyczyna: normalizacja mapy (suma + 1e-6) przy mapie bliskiej zera daje ogromne gradienty TV i OT, które przeważają nad stratą
  liczby. Dwie próby nieudane; B4 opisuję jako nieudaną adaptację DM-Count do CSRNet (nie ocena metody). Dalsze próby tylko na prośbę.

### 2026-12-06: modele B na rozmytej walidacji (`blur_B`, zadanie 3613208)

- 25 plików z Atheny (`results/analysis/rozmycie/`, 5 modeli × σ = 0–4); notebook 18 przeliczony (A1 z modelami B osobno).
- MAE przy σ = 4 (wzrost względem σ = 0): CSRNet 120 epok 21,08 (×7,2), B1 s = 1000 23,25 (×7,4), B2 wycinek 512 20,41 (×7,7),
  **B3 augmentacja odpornościowa 8,51 ± 0,63 (×2,6)**, YOLO26m 13,51 (×5,1). Bias B3 ≈ 0 do σ = 3 (CSRNet −14,5), przy σ = 4 −5,9.
- Wniosek: augmentacja odpornościowa usuwa „gaśnięcie” mapy przy rozmyciu; B3 przy σ ≥ 2 lepszy od YOLO na rozmytej walidacji.
  Zastrzeżenie: rozmycie σ ≤ 2,5 px było w treningu B3 (test częściowo w rozkładzie treningowym). B2 i B1 tracą jak główny CSRNet,
  więc zysk B2 na teście ma inną przyczynę (kontekst / gęstsze wycinki).
- Rysunek zbiorczy B1–B3 na teście: `figures/uzup_eksperymenty_B_test.{pdf,png}` (MAE łącznie i w rodzinach domen, zapaść i fałszywe zliczenia;
  tabela `results/analysis/uzup_eksperymenty_B_test.csv`; notebook 18). Ziarna B2 (43, 44) dołączą się automatycznie po pobraniu.

### 2026-12-06: B2 (wycinek 512), ziarna 43 i 44 — walidacja

- Pobrane `csrnet_geom_scale_cosine_ep120_crop512_seed43/44` (zadania 3613211/12): `history.csv`, `best.pt`, `eval_validation`.
  Brak jeszcze `eval_test` i plików rozmycia dla tych ziaren.
- Reguła (zapisana przed treningiem: oba kryteria niższe o > 0,1 od CSRNet 120 epok, 3 ziarna):
  najlepsze MAE walidacji 2,644 / 2,707 / 2,620 → **2,657 ± 0,045** (wzorzec 2,942 ± 0,012, różnica −0,29);
  średnia 5 ostatnich ewaluacji 2,844 / 3,002 / 2,816 → **2,887 ± 0,100** (wzorzec 3,160 ± 0,043, różnica −0,27).
  **Reguła spełniona**, także dla każdego ziarna osobno; najlepsza epoka 82–96 (jak w modelu głównym).
- Następny krok: test raz na ziarno (`test_crop512`) i rozmycie (`blur_crop512`), potem średnia testowa B2 z 3 ziaren.

### 2026-12-07: wyniki B2 (3 ziarna), B6, B7, B8, B10

- Pobrane z Atheny: 19 modeli (`pobierz_wyniki.ps1`), `eval_test` ziaren 43/44 B2 (`pobierz_eval_test.ps1`), rozmycie B2 (scp).
  Przeliczone notebooki 01 (spójność OK), 02, 16, 18; analiza reguł skryptem (scratchpad `analiza_b678.py`); nowy rysunek `uzup_znane_nowe_pola`.
- **B2:** test 15,36 ± 0,41 (ziarna 14,88 / 15,64 / 15,56); −2,37 vs CSRNet 120 epok (CI po domenach [−3,62; −1,13]). Poprawa realna, ale
  mniejsza niż z 1 ziarna; gorszy od B3 i YOLO. Przy rozmyciu traci jak główny CSRNet (wszystkie 3 ziarna).
- **B6:** YOLOv8m i YOLO11m z 3 ziarnami nie różnią się od YOLO26m wg reguły (największa różnica 11m geom +2,01 przy 2 sd = 2,15).
- **B8:** Faster R-CNN test 11,36 (bias −11,1), między YOLO a CSRNet; brak zapaści i fałszywych zliczeń; najsłabszy na UQ.
- **B7:** reguła spełniona: znane pola CSRNet − YOLO (próg ze znanych) +1,12 pp w 2 sd; nowe pola +13,3 pp > 2 sd → wniosek utrzymany.
- **B10:** bez przecieku znane pola CSRNet 7,69 ± 0,13, YOLO 7,18 ± 0,14 (+0,51 pp, spójne między ziarnami); nowe pola +12,6 pp.
  Przeciek wycinków praktycznie nie zmieniał błędu (≤ 0,6 pp), więc wcześniejsze zdanie „test znanych pól zbyt optymistyczny” poprawione
  w podsumowaniu (25c): sąsiedzi istnieli, ale nie zaniżali błędu.

### 2026-12-08: wartości do tekstu pracy; notebook 16 z 3 ziarnami generacji YOLO i B2 oraz Faster R-CNN

- `docs/wartosci_do_pracy_2026-12-08.md`: liczby do komórek `% TODO (Marta)` (tabela testowa 5.9, bootstrap, walidacja 5.7, tabela B 5.17,
  bibliografia Faster R-CNN).
- Notebook 16 (generator `make_nb16.py`): porównania YOLOv8m i YOLO11m oraz B2 liczone z 3 ziaren (wcześniej 1 ziarno: np. YOLOv8m default
  − YOLO26m +1,75, teraz +0,32); dopisane wiersze Faster R-CNN (− YOLO26m +1,59, CI po domenach [−0,44; +4,09]; − CSRNet −6,37) oraz
  known80g. Tabele `komplet_wyniki.csv`, `komplet_bootstrap.csv` przeliczone.
- `figures/dane_augmentacja.{pdf,png}` skopiowane z `outputs/figures/` (wersja z wierszem geom_scale).

### 2026-12-08: B4 v3, DM-Count po diagnozie zapadania (reguły przed startem)

- **Diagnoza** (`check_dm_count.py`, bez treningu: jedna partia 4 wycinków na CPU, bez kroku optymalizatora):
  - gradient OT poprawny: potencjał β z Sinkhorna = różnica skończona kosztu OT (0,239623 / 0,239623), reguła łańcuchowa względem
    nieznormalizowanej mapy zgodna (59,8159 / 59,8159);
  - **przyczyna zapadania v1 i v2:** w inicjalizacji (wagi wyjścia N(0; 0,01), bias 0) masa mapy wynosi 0,002 kłosa na wycinek
    (wycinki mają 1–3 kłosy). Gradienty OT i TV mają czynnik 1 / masa, a w v1 (piksele) gradient OT był 4 · 10⁵ razy większy od gradientu
    straty liczby (w v2 23 razy). Spychały komórki poniżej zera, gdzie `clamp(min=0)` zeruje gradient OT/TV; stan „mapa ≈ 0” jest stabilny,
    a Adam po ogromnych gradientach praktycznie wygasza sygnał straty liczby. Oficjalny DM-Count tego nie ma: ReLU na wyjściu i 100–1000
    osób na wycinek (masa startowa duża).
- **Poprawki v3** (`src/dm_count.py`, `src/model.py`, `train.py`; model główny i stare konfiguracje bez zmian, sprawdzone: model główny
  wczytany nowym sposobem daje identyczną sumę mapy):
  1. wyjście przez softplus (`output_activation: softplus`): mapa zawsze dodatnia, gradient wszędzie; ta sama mapa w stracie i w ocenie
     (`csrnet_from_checkpoint` w `evaluate.py`, `blur_test.py`, `save_predictions.py` czyta aktywację z konfiguracji checkpointu);
  2. bias wyjścia z danych (`output_bias_from_data`): na starcie suma mapy ≈ średnia liczba kłosów (masa 2,8 na wycinek zamiast 0,002);
  3. `dm_min_mass: 1.0`: mianownik normalizacji ≥ 1 kłos (zabezpieczenie);
  4. `dm_w_ot: 1.0` przy współrzędnych znormalizowanych: stosunek norm gradientu OT do gradientu liczby na starcie 0,02–0,13 (3–10 kłosów
     na wycinek). Odniesienie: oficjalne ustawienie (512 px, piksele, w_ot 0,1) przy 100 / 300 / 1000 osobach daje 1,09 / 0,16 / 0,025.
     Dla porównania v1 (piksele): 31–404, v2 (znorm., w_ot 0,1): 0,002–0,013. TV (w_tv 0,01) rzędu 0,001–0,002, jak w oficjalnym (0,003–0,008).
  - do dziennika treningu dochodzą średnie składowe straty na epokę (`count`, `ot`, `tv`, `mass`, `wd_px2`).
- **Kryteria krótkiej próby** `configs/colab_smoke_dmcount_v3.yaml` (32 obrazy, 10 epok, jak próby v1/v2; odniesienie: MSE w tej samej
  próbie przewidywał 23,9 ± 8,0): próba udana, jeśli (a) brak NaN, (b) średnia masa na wycinek w każdej epoce > 0,5 · średniej liczby kłosów
  na wycinek (ok. 1,4), (c) predykcje walidacyjne po 10 epokach: odchylenie standardowe > 2 kłosy i średnia w przedziale 0,5–1,5 × średniej
  prawdziwej liczby. Niespełnione → v3 przerwany, B4 zostaje nieudany (bez kolejnych poprawek).
- **Reguła pełnego treningu** (jak B1–B4): `configs/colab_csrnet_geom_scale_cosine_ep120_dmcount_v3.yaml`, 1 ziarno; lepszy od CSRNet 120 epok,
  jeśli na walidacji najlepsze MAE i średnia 5 ostatnich ocen są niższe o ponad 0,1 (2,942 i 3,160). Test raz, po treningu, niezależnie
  od wyniku; rozmycie walidacji jak B1–B3. Model główny się nie zmienia.

### 2026-12-08: B4 v3, krótka próba niespełniona, B4 zamknięty

- `colab_smoke_dmcount_v3` (Athena, zadanie 3619213; 32 obrazy, 10 epok): bias wyjścia −1,153 (44,9 kłosa na obraz).
  (a) brak NaN: spełnione; (b) masa na wycinek 2,807–2,809 w każdej epoce (> 1,4): spełnione, **zapadania już nie ma**;
  (c) predykcje walidacyjne (1476 zdjęć): średnia 44,93, **sd 0,00** (min = max = 44,9; prawdziwe 30,05 ± 18,04): **niespełnione**.
  MAE walidacji identyczne po 5 i 10 epokach (21,88 na 16 obrazach; na pełnej walidacji 19,27).
- Interpretacja: poprawki v3 usunęły pułapkę startową, ale model nie wyszedł z punktu startowego (mapa = stała z biasu). Sygnał
  przestrzenny (OT, TV) jest na starcie ok. 50 razy słabszy od straty liczby, która przy 1–3 kłosach na wycinek zmienia znak między
  partiami; w 80 krokach (lr 1e-5) sieć się nie ruszyła. Czy pełny trening (ok. 110 tys. kroków) by się nauczył, z tej próby nie wynika.
- **Zgodnie z regułą zapisaną przed próbą: v3 przerwany, B4 = nieudana adaptacja DM-Count do CSRNet (trzy próby), bez dalszych poprawek.**
  Opis do pracy: strata DM-Count jest projektowana dla scen z setkami obiektów na wycinek; przy 1–3 kłosach na wycinek 256 px normalizacja
  mapy (czynnik 1 / masa) daje albo zapadnięcie (v1, v2), albo, po zabezpieczeniu, brak sygnału uczącego w krótkiej próbie (v3).

### 2026-12-08: przedziały bootstrap w podsumowaniu; B2 per pole; skrypt symulacji z drona

- `podsumowanie.md` 25b i 25c: przedziały bootstrap przepisane z `komplet_bootstrap.csv` (różnice w 2. miejscu po przecinku wynikały
  z osobnego losowania w skrypcie analizy; teraz jedno źródło, to samo co w tekście pracy). Nieaktualne zdanie „test ziaren 43/44 w toku” poprawione.
- **B2 per pole** (notebook 18, nowa komórka; generator `add18c.py`; `uzup_b2_domeny.csv`, `figures/uzup_b2_domeny.{pdf,png}`):
  B2 istotnie lepszy od CSRNet 120 epok w 14 z 18 domen testowych, gorszy w 1 (CIMMYT_3 +0,3), bez różnicy w 3. Największe zyski:
  Terraref_1 −7,1, KSU_1 −5,1, KSU_2 −4,4, KSU_3 −4,0; zapaść w KSU_1 41 → 23 zdjęcia. KSU nadal 2–3 razy gorsze od YOLO.
- **Symulacja zdjęć z drona** (nowe: `drone_test.py`, `slurm/drone.sh`; analiza uzupełniająca, post hoc, bez treningu): zdjęcia testowe
  pomniejszone ×1, ×2, ×3, ×4 (1024 / 512 / 344 / 256 px, Lanczos), modele bez zmian, YOLO z progiem z walidacji przy 1024 px.
  Modele: CSRNet 120 epok, B2, B3, YOLO26m default (po 3 ziarna). Kontrola lokalna (3 zdjęcia, CPU): przy ×1 predykcje identyczne
  z `predictions_test.csv` (różnica 0,0000) dla CSRNet i YOLO. Pytanie: czy przy małych kłosach mapa gęstości odrabia straty względem detektora.
  Wynik nie wpływa na żaden wybór modelu; w pracy jako materiał do „dalszych prac”.

### 2026-12-09: symulacja zdjęć z drona, wyniki (analiza uzupełniająca, post hoc)

- Athena (zadanie po wgraniu wag modeli głównych z laptopa: CSRNet 120 epok i YOLO26m były trenowane na Colabie, na Athenie ich nie było;
  pierwsze zadanie 3620094 zatrzymało się na braku `best.pt`). 48 plików `results/analysis/dron/` (12 modeli × 4 pomniejszenia).
- Kontrola ×1: CSRNet < 0,1 kłosa różnicy względem oceny testowej, YOLO26m (ziarno 42) 21 zdjęć różni się o 1 detekcję (pewność przy progu,
  inne GPU), MAE identyczne (9,71); w notebooku tolerancja „≤ 1 kłos i MAE ± 0,05”.
- Notebook 18 (generator `add18d.py`), tabele `uzup_dron*.csv`, rysunek `uzup_dron.{pdf,png}`. Wyniki: `podsumowanie.md` 25d.
  MAE ×1 → ×4: CSRNet 17,7 → 38,2 (×2,2), B2 15,4 → 37,8, B3 13,0 → 39,8, YOLO 9,8 → 36,0 (×3,7). CSRNet − YOLO: +8,0 / +3,5 / +0,9 (n.s.) / +2,2.
  Wniosek: przy małych kłosach zawodzą wszystkie (ekstrapolacja poza zakres skali treningu), mapa gęstości traci wolniej, ale nie wygrywa.

### 2026-12-31: dopracowanie rysunków do pracy (tylko opisy i układ, bez zmian obliczeń)

- `analysis/common.py`: przecinek dziesiętny na osiach liniowych (`PLFormatter`, nakładany przy zapisie do `figures/`) i funkcja `pl()`
  (minus „−”, „−0,0” → „0,0”). `requirements.txt`: `adjustText` (podpisy punktów bez nakładania w notebookach 09 i 17).
- Notebooki 03, 05, 06, 07, 09, 12, 13, 14, 16, 17, 18 i `make_figures.py`: jednolite nazwy na rysunkach („CSRNet, model główny”, „YOLO26m”,
  „augm. domyślna / wyrównana”, „CSRNet, s = 1000 / wycinek 512 / augm. odpornościowa”), ziarno zamiast seed, „referencyjna” zamiast
  „prawdziwa”, „średni błąd ze znakiem” zamiast bias, α zamiast λ, bez kodów B1–B4 i bez nadtytułów; mniejsze rozmiary, większe czcionki,
  legendy pod wykresem tam, gdzie zasłaniały dane. Pomarańczowy tylko dla „szkodzi / trudne domeny” i augm. odpornościowej
  (w rysunkach danych zbiór walidacyjny jest teraz fioletowy). Nazwy w CSV bez zmian; wartości w `results/` bez zmian.
- Korelacja rang walidacja–test dla 6 wariantów detektorów (notebook 16): średnie z 3 ziaren +0,77, samo ziarno 42 +0,71.
  Liczba +0,89 z raportu (13.11, A2) pochodzi ze starszego przebiegu A2 (commit 2164163), w którym YOLO26m miał średnie z 3 ziaren,
  a YOLOv8m i YOLO11m tylko ziarno 42 (zestawienie mieszane). Aktualna, spójna wartość to +0,77; tekst pracy (5.15, tabela
  „Inne kryteria walidacyjne”) i raport 13.11 do poprawy.

### 2026-12-31: korelacja rang walidacja–test dla CSRNet: skąd −0,82

- −0,82 („7 wariantów”, `podsumowanie.md` sek. 5, raport ok. l. 1458, wpis 30.11) policzono 30.11 w notebooku 16 (komórka 4,
  `show["MAE wal."].rank().corr(show.MAE.rank())`), zanim pobrano `eval_test` dla kary α = 1. Zestaw: crop_only (3 ziarna), cosine (1),
  geom_scale (1), geom_scale + cosine 60 ep. (3), 120 ep. (3), kara α = 0,01 (1), α = 0,1 (1); średnie z dostępnych ziaren.
  Na aktualnych predykcjach ten sam zestaw daje dokładnie −0,82, więc liczba nie była błędna, tylko policzona na niepełnym zestawie.
  Pierwsza zacommitowana wersja notebooka 16 (2d98342) ma już α = 1 i wynik −0,69 (8 wariantów).
- Aktualnie (średnie z ziaren): 8 wariantów −0,69 (spójne z tabelą „Inne kryteria walidacyjne”); 5 wariantów bez kary −0,80;
  7 wariantów bez α = 1 −0,82. Samo ziarno 42: −0,55 / −0,80 / −0,64. Warianty thesis_aug, crop384, box_kernel nie mają oceny testowej.
- Do poprawy w pracy (5.15, 6.4): „dla ośmiu wariantów CSRNet −0,69 (bez trzech wariantów z karą za liczbę: −0,80)”.
  W `podsumowanie.md` (sek. 5 i A2) „−0,82 (7 wariantów)” oraz „przy 9 zamiast 7” są nieaktualne (powinno być 8 wariantów, −0,69).
