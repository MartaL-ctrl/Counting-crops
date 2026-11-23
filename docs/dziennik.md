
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
