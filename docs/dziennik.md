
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
