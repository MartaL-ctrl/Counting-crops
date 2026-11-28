# Wybór detektora YOLO i augmentacji - uzasadnienie i źródła

Stan na 2026-11-17. Notatka do rozdziału o metodzie porównawczej (detekcja obiektów).
Przy każdym źródle zaznaczono, czy zostało przeczytane (strona otwarta i sprawdzona),
czy znane tylko z opisu w wynikach wyszukiwania. Źródła z tej drugiej grupy przed cytowaniem
w pracy trzeba przeczytać samodzielnie.

## 1. Który YOLO

### Decyzja

**YOLO26m** (Ultralytics), wagi wstępnie wytrenowane na COCO, wejście 1024 × 1024.

### Dlaczego

1. **Jedyne znalezione porównanie na tym samym zbiorze i podziale.** Praca WheatHead-26M [1]
   trenuje YOLOv8n/s/m i YOLO26s/m na GWHD 2021 z oficjalnym podziałem (3657 / 1476 / 1382 obrazy -
   ten sam co w naszym CSRNet). Najlepszy był YOLO26m: mAP@0,5 = 0,762 i mAP@0,5:0,95 = 0,363
   na teście (YOLOv8m: 0,734 / 0,333; YOLO26s: 0,736 / 0,322), przy 15,8% mniejszej liczbie
   parametrów niż YOLOv8m. Liczenie kłosów: MAE 8,09 (YOLO26m) vs 8,92 (YOLOv8m).
   Zastrzeżenie autorów: YOLOv8 i YOLO26 trenowano z różnymi ustawieniami optymalizacji
   i augmentacji, więc porównanie wersji nie jest w pełni kontrolowane.
2. **Najnowsza wersja, z poprawkami dla małych obiektów.** YOLO26 (Ultralytics, styczeń 2026) [2]:
   na COCO o 1,6-2,8 pkt AP lepszy niż YOLO11 w tych samych rozmiarach [3]. Dokumentacja [2] opisuje
   przypisywanie etykiet STAL, które „poprawia pokrycie etykietami małych obiektów” (kłosy są małe:
   mediana ok. 70 px na obrazie 1024 px), oraz opcjonalną głowicę bez NMS (one-to-one).
   NMS usuwa nakładające się ramki, a w gęstych łanach prawdziwe kłosy na siebie nachodzą,
   więc to cecha istotna dla liczenia.
3. **Rozmiar m** - kompromis między dokładnością a czasem na Colabie (T4). Rozmiar m był najlepszy
   w [1]; l i x są 1,3-2,8 razy droższe obliczeniowo (FLOPs w [2]).
4. **Biblioteka Ultralytics** - standard w pracach o detekcji kłosów (YOLOv8 [4], YOLO11 [5],
   YOLO26 [1]), gotowe wznawianie treningu, walidacja mAP i zapis wszystkich ustawień (`args.yaml`).

Alternatywy brane pod uwagę:
- **YOLOv8** - najczęściej cytowany w literaturze rolniczej, m.in. jako punkt odniesienia dla
  map gęstości w DMseg-Count [4]. Starszy, w [1] gorszy od YOLO26m.
- **YOLO11** - w pracy o GWHD [5] YOLO11n ≈ YOLOv8n (mAP@0,5 90,8 vs 90,8; na podzbiorze
  i z innym podziałem niż oficjalny - nieprzeczytane w całości).

### Ustawienia treningu (configs/colab_yolo26m_*.yaml)

| ustawienie | wartość | uzasadnienie |
|---|---|---|
| `imgsz` | 1024 | natywna rozdzielczość GWHD; zmniejszenie do 640 (domyślne) zmniejsza kłosy o 37%. Rozdzielczość oryginalną stosują też [6] i [7]. CSRNet także ocenia całe obrazy 1024 px |
| `epochs` / `patience` | 80 / 15 | jak w [1] (ten sam zbiór i podział) |
| `cos_lr` | true | jak w [1]; spójne z najlepszym wariantem CSRNet (cosine) |
| `optimizer` | auto | domyślne Ultralytics: AdamW albo MuSGD zależnie od liczby iteracji [8] |
| `max_det` | 1000 | domyślne 300; najgęstsze obrazy mają ponad 150 kłosów, a do wyboru progu zapisujemy też detekcje o niskiej pewności |
| `seed` | 42 | jak w CSRNet |

### Jak YOLO liczy kłosy

Liczba kłosów = liczba detekcji z pewnością ≥ próg. Próg wybierany jest na **zbiorze walidacyjnym**
(najmniejsze MAE w siatce 0,05-0,95), a na teście używamy progu z walidacji. Tak samo robi [1]
(„progi liczenia wybrane wyłącznie na walidacji”). Dla porównania zapisujemy też MAE
przy domyślnym progu 0,25.

MAE/RMSE liczby kłosów raportujemy **osobno** od mAP (jakości ramek). Wg [9] wyższe mAP
nie musi oznaczać dokładniejszego liczenia w gęstych łanach.

## 2. Augmentacje dla YOLO

### Problem

CSRNet trenowano z augmentacjami wybranymi eksperymentalnie na walidacji (najlepszy: geom_scale -
skala ×0,6-1,4, odbicie, obrót o 90°, bez zmian kolorów). Ultralytics ma własny zestaw domyślny
(m.in. mosaic, zmiany HSV). Pytanie: które augmentacje dać YOLO, żeby porównanie było uczciwe?

### Co robi literatura

- Prace o detekcji kłosów zwykle zostają przy **domyślnych augmentacjach biblioteki**: [6] stosuje
  „oficjalne ustawienia domyślne” (mosaic + mixup), [1] - HSV, przesunięcie, skala, odbicia, mosaic
  i mały mixup, a [7] zostawia mosaic, bo pomaga przy małych obiektach. W [7] to deklaracja autorów,
  nie zmierzony efekt.
- Dokumentacja Ultralytics [10]: mosaic jest „bardzo skuteczny przy wykrywaniu małych obiektów”,
  ale utrudnia trening. Zaleca się zaczynać od niewielkiego zestawu augmentacji.
- Nie znaleziono pracy, która kontrolowałaby augmentacje przy porównaniu map gęstości z detekcją
  (np. DMseg-Count [4] nie opisuje augmentacji dla YOLOv8).

### Decyzja: dwa warianty, różniące się tylko augmentacjami

1. **`yolo26m_default` (wariant główny)** - domyślne augmentacje Ultralytics [8], wpisane jawnie
   w konfiguracji (wartości z dokumentacji, żeby nie zależały od wersji biblioteki):
   HSV (0,015 / 0,7 / 0,4), przesunięcie ±10%, skala ×0,5-1,5, odbicie poziome 0,5,
   mosaic 1,0 (wyłączany w ostatnich 10 epokach). Uzasadnienie: tak YOLO jest używane w literaturze
   [1, 6, 7], a każda metoda dostaje swój najlepszy, typowy przepis treningowy. Zakres skali
   i tak obejmuje geom_scale z CSRNet (×0,6-1,4).
2. **`yolo26m_geom` (kontrola)** - augmentacje odpowiadające geom_scale z CSRNet: skala ×0,6-1,4,
   odbicia poziome i pionowe, przesunięcie ±10%, **bez** HSV i bez mosaic. Obrót o 90° nie istnieje
   w Ultralytics; dwa odbicia dają 4 z 8 orientacji (w tym obrót o 180°). Zdjęcia GWHD są robione
   z góry, więc każda orientacja jest realistyczna.

Wynik obu wariantów odpowiada na pytanie, czy wniosek z porównania CSRNet vs YOLO zależy od
augmentacji detektora. Do porównania końcowego bierzemy wariant lepszy **na walidacji**.

Drobna uwaga: jeśli w środowisku jest zainstalowana biblioteka albumentations (w Colabie jest),
Ultralytics stosuje dodatkowo rozmycie, skalę szarości i CLAHE z prawdopodobieństwem 1% [10],
w obu wariantach jednakowo.

## Źródła

Przeczytane:

1. *Cross-Domain Wheat Head Detection and Counting Using YOLOv8 and YOLO26: An Accuracy–Efficiency
   Study on GWHD 2021* („WheatHead-26M”), przyjęte na IEEE WIECON-ECE 2026; kod i opis:
   https://github.com/shawna175/WheatHead-26M (nazwiska autorów i DOI mają być dodane po publikacji -
   sprawdzić przed cytowaniem).
2. Ultralytics, *YOLO26* - dokumentacja modelu: https://docs.ultralytics.com/models/yolo26
4. Zang H., Peng Y., Zhou M., Li G., Zheng G., Shen H., *Automatic detection and counting of wheat spike
   based on DMseg-Count*, Scientific Reports 14:29676, 2024, doi:10.1038/s41598-024-80244-1,
   https://pmc.ncbi.nlm.nih.gov/articles/PMC11607314 (przeczytane częściowo).
8. Ultralytics, *Configuration* (domyślne wartości argumentów treningu): https://docs.ultralytics.com/usage/cfg/
10. Ultralytics, *Data augmentation using Ultralytics YOLO*: https://docs.ultralytics.com/guides/yolo-data-augmentation

Znane tylko z wyników wyszukiwania - przeczytać przed cytowaniem:

3. Ultralytics, *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*, arXiv:2606.03748, 2026.
5. *Wheat Head Detection in Field Environments Based on an Improved YOLOv11 Model*, Agriculture 15(16):1765,
   2025, doi:10.3390/agriculture15161765 (strona MDPI odmówiła dostępu automatycznego).
6. *Improving Out-of-Distribution Robustness for Wheat Head Detection: A Lightweight Modified YOLOv13
   Approach*, Agronomy 16(14):1370, 2026, https://www.mdpi.com/2073-4395/16/14/1370
7. *Wheat spike and spikelet detection and counting from high-resolution digital imagery using YOLO with
   Oriented Bounding Boxes*, Scientific Reports, 2026, https://www.nature.com/articles/s41598-026-55761-w
   (strona wymagała logowania).
9. jw. [7] - stwierdzenie, że mAP nie musi przewidywać dokładności liczenia (YOLOv11 MAE 4,538 przy
   niższym mAP niż YOLOv12).

Zbiór danych: David E. i in., *Global Wheat Head Detection 2021: An Improved Dataset for Benchmarking
Wheat Head Detection Methods*, Plant Phenomics 2021, doi:10.34133/2021/9846158.

## 3. Porównanie augmentacji CSRNet i YOLO (sprawdzone 2026-11-24)

Źródła wartości: CSRNet – `src/dataset.py: AUGMENTATION_PROFILES["geom_scale"]`; YOLO – faktycznie użyte
ustawienia zapisane przez Ultralytics w `outputs/<run>/args.yaml` (yolo26m_default, yolo26m_geom,
yolo26m_geom_seed43 – oba seedy geom identyczne); implementacja – `ultralytics/data/augment.py` (8.4.215).

| augmentacja | CSRNet geom_scale | YOLO geom | YOLO default |
|---|---|---|---|
| wejście w treningu | losowy wycinek 256 × 256 z obrazu 1024 (1 na obraz na epokę) | cały obraz 1024 × 1024 | cały obraz 1024 × 1024 |
| skala | s ~ U[0,6; 1,4] | s ~ U[0,6; 1,4] (`scale: 0.4`) | s ~ U[0,5; 1,5] (`scale: 0.5`) |
| przesunięcie | (położenie wycinka losowe) | ±10% (`translate: 0.1`) | ±10% |
| odbicie poziome | p = 0,5 | p = 0,5 | p = 0,5 |
| odbicie pionowe | – (zastępuje je obrót) | p = 0,5 | – |
| obrót o 90° | k·90°, k ∈ {0, 1, 2, 3} | – (brak w Ultralytics; `degrees: 0`) | – |
| liczba orientacji | 8 (obrót × odbicie) | 4 (tożsamość, odbicie poziome, pionowe, obrót o 180°) | 2 |
| zmiany kolorów (HSV) | – | – (`hsv_h/s/v: 0`) | 0,015 / 0,7 / 0,4 |
| mozaika (mosaic) | – | – (`mosaic: 0`) | 1,0, wyłączana w ostatnich 10 epokach |
| mixup / cutmix / kopiuj-wklej | – | – (0 / 0 / 0) | – (0 / 0 / 0) |
| rozmycie, skala szarości, CLAHE (albumentations) | – | p = 0,01 każde, jeśli w środowisku jest albumentations (do sprawdzenia w logu treningu) | jw. |
| `auto_augment`, `erasing` | – | w `args.yaml` (randaugment, 0,4), ale działają tylko w klasyfikacji – w detekcji bez efektu | jw. |

**Wniosek: YOLO geom jest wyrównane z CSRNet geom_scale** w tym, co da się ustawić: ta sama skala, odbicie
poziome, brak zmian kolorów, brak mozaiki i mixup. YOLO default to wariant „praktyczny” z domyślnym
przepisem Ultralytics.

Różnice, których nie da się wyrównać (do rozdziału „Metoda”):
1. **Obrót o 90°:** Ultralytics go nie ma; zastępują go dwa odbicia, które dają 4 z 8 orientacji
   (brak obrotów o 90° i 270° oraz ich odbić).
2. **Wejście:** CSRNet uczy się na wycinkach 256 px, YOLO na całych obrazach 1024 px. Losowe położenie
   wycinka w CSRNet pełni podobną rolę jak przesunięcie ±10% w YOLO, ale nie jest tym samym.
3. **Pomniejszanie (s < 1):** CSRNet wycina większy obszar i skaluje go do 256 px, więc nadal widzi same
   zdjęcie. YOLO pomniejsza cały obraz, a puste brzegi wypełnia szarym kolorem (114, 114, 114).
4. **Kłosy przy brzegu:** CSRNet zostawia kłos, jeśli jego środek leży w wycinku. YOLO po przekształceniu
   odrzuca ramki mniejsze niż 2 px albo zachowujące mniej niż 10% pierwotnej powierzchni (`box_candidates`).
5. **Drobne augmentacje albumentations** (p = 0,01) w YOLO, których CSRNet nie ma. Wpływ znikomy, ale do opisania.

Porównanie **praktyczne** (CSRNet geom_scale vs YOLO default) odpowiada na pytanie, która metoda jest lepsza,
gdy każdą trenujemy typowym dla niej przepisem. Porównanie **wyrównane** (CSRNet geom_scale vs YOLO geom)
odpowiada na pytanie, czy różnica wynika z samej metody (mapa gęstości vs detekcja), a nie z innych augmentacji.
