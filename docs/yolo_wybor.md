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
