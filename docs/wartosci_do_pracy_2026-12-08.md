# Wartości do komórek `% TODO (Marta)` (stan 8.12.2026)

Źródła: `results/analysis/komplet_wyniki.csv` i `komplet_bootstrap.csv` (notebook 16 przeliczony 8.12, porównania YOLOv8m, YOLO11m
i B2 z 3 ziaren, Faster R-CNN dopisany), `uzup_eksperymenty_B_test.csv` (notebook 18). Średnia ± sd z ziaren; MAE w kłosach;
ē = średni błąd ze znakiem (bias, przewidziane − prawdziwe). Wszystko poza modelami głównymi to wyniki uzupełniające (post hoc).

## 1. Tabela testowa (5.9)

| model | ziarna | MAE | RMSE | ē | rMAE % | MAE ≤ 34 | MAE 35–54 | MAE > 54 |
|---|---|---|---|---|---|---|---|---|
| CSRNet 120 epok ★ (dla kontroli) | 3 | 17,73 ± 0,77 | 28,52 ± 0,96 | −9,92 ± 1,32 | 36,3 | 13,95 | 14,05 | 23,90 |
| YOLO26m default ★ (dla kontroli) | 3 | 9,77 ± 1,33 | 13,09 ± 1,82 | −6,46 ± 2,00 | 20,0 | 7,41 | 8,65 | 12,62 |
| YOLOv8m default | 3 | 10,09 ± 1,31 | 13,55 ± 1,57 | −7,66 ± 2,80 | 20,7 | 6,63 | 9,48 | 13,40 |
| YOLOv8m geom | 3 | 10,97 ± 0,98 | 14,41 ± 1,18 | −9,60 ± 1,61 | 22,5 | 6,79 | 10,01 | 15,15 |
| YOLO11m default | 3 | 11,22 ± 1,93 | 15,02 ± 2,74 | −8,47 ± 1,45 | 23,0 | 7,55 | 10,35 | 14,91 |
| YOLO11m geom | 3 | 11,66 ± 1,08 | 15,19 ± 1,23 | −10,23 ± 1,26 | 23,9 | 7,06 | 10,38 | 16,46 |
| Faster R-CNN R50-FPN v2 | 1 | 11,36 | 15,04 | −11,05 | 23,3 | 5,18 | 9,75 | 17,71 |

(sd w grupach liczności: w `komplet_wyniki.csv`, kolumny `MAE ≤34 sd` itd.)

## 2. Tabela bootstrap (różnica MAE, CI 95% po zdjęciach / po domenach)

| porównanie | różnica | CI po zdjęciach | CI po domenach | istotna po domenach |
|---|---|---|---|---|
| **Faster R-CNN − YOLO26m default (3)** | +1,59 | [+1,20; +1,99] | [−0,44; +4,09] | nie |
| Faster R-CNN − CSRNet 120 epok (3) | −6,37 | [−7,55; −5,28] | [−12,30; −0,18] | tak |
| YOLOv8m default (3) − YOLO26m default (3) | +0,32 | [+0,12; +0,53] | [−0,32; +1,05] | nie |
| YOLO11m default (3) − YOLO26m default (3) | +1,45 | [+1,22; +1,69] | [+0,32; +2,79] | tak |
| YOLOv8m geom (3) − YOLO26m geom (3) | +1,32 | [+1,07; +1,56] | [−0,15; +2,98] | nie |
| YOLO11m geom (3) − YOLO26m geom (3) | +2,01 | [+1,79; +2,23] | [+0,92; +3,11] | tak |
| B2 wycinek 512 (3) − CSRNet 120 epok (3) | −2,37 | [−2,64; −2,11] | [−3,65; −1,17] | tak |
| B2 wycinek 512 (3) − YOLO26m default (3) | +5,59 | [+4,83; +6,41] | [+1,55; +10,21] | tak |

Grupy liczności dla Faster R-CNN − YOLO26m: ≤ 34 −2,23 [po domenach −3,22; −0,04], 35–54 +1,10 [−0,39; +2,86],
> 54 +5,10 [+1,65; +8,40]. Faster R-CNN jest lepszy przy rzadkich łanach i gorszy przy gęstych.

**Uwaga, zmiana względem starszej wersji tabeli:** wcześniej wiersze YOLOv8m i YOLO11m miały 1 ziarno (np. YOLOv8m default − YOLO26m
+1,75). Teraz są z 3 ziaren (+0,32). Jeśli w tekście są stare liczby, trzeba je podmienić. Przy regule B6 (różnica > 2 sd **i** CI po domenach
bez 0) żadna generacja nie różni się realnie od YOLO26m: dla YOLO11m CI po domenach wyklucza 0, ale różnica mieści się w 2 sd ziaren
(2 sd = 3,85 dla default i 2,15 dla geom).

## 3. 5.7: MAE walidacyjne (3 ziarna)

| model | default | geom |
|---|---|---|
| YOLO26m | 2,66 ± 0,11 | 2,69 ± 0,08 |
| YOLOv8m | 2,61 ± 0,18 | 2,80 ± 0,14 |
| YOLO11m | 2,83 ± 0,23 | 3,10 ± 0,21 |

Faster R-CNN (1 ziarno): 2,92 (próg 0,33 z walidacji).

## 4. Tabela eksperymentów B (5.17)

- **B2 walidacja (3 ziarna):** najlepsze MAE **2,66 ± 0,05** (2,644 / 2,707 / 2,620), średnia 5 ostatnich ewaluacji **2,89 ± 0,10**
  (2,844 / 3,002 / 2,816); reguła spełniona. Test 15,36 ± 0,41.
- **Zapaść dla s = 1000 (B1):** **140** zdjęć (prawdziwych > 40 kłosów, przewidziane < 15). Dla porównania CSRNet 120 epok 98, B2 62 (średnia z 3 ziaren:
  57 / 70 / 58 → 61,7), B3 16,3, YOLO26m 3,7, Faster R-CNN 1 (średnie z ziaren). Fałszywe zliczenia (≤ 15 → > 50): B1 20, CSRNet 15,
  B2 10,7, B3 0,3, YOLO26m 2,7, Faster R-CNN 0.
- **MAE KSU dla Faster R-CNN:** **14,7** (Terraref 7,5; UQ 20,0; pozostałe 6,0). Dla porównania KSU: CSRNet 37,0, B2 32,8, B3 25,6,
  YOLO26m 14,0.
- Pozostałe rodziny domen dla B2 (3 ziarna): KSU 32,8, Terraref 15,6, UQ 8,6, pozostałe 6,6.

## 5. Bibliografia: Faster R-CNN

Ren S., He K., Girshick R., Sun J. *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks.*
Advances in Neural Information Processing Systems 28 (NIPS 2015), **s. 91–99**. (Wersja czasopismowa: IEEE TPAMI 39(6), 2017,
s. 1137–1149.) Przed wpisaniem sprawdź strony w DBLP albo Google Scholar.
Wariant „v2” z torchvision (ResNet-50 FPN v2) opiera się na: Li Y., Xie S., Chen X., Dollár P., He K., Girshick R. *Benchmarking Detection
Transfer Learning with Vision Transformers*, arXiv:2111.11429 (2021). Warto go zacytować w opisie B8.

## 6. Pliki rysunków (do commitu, potem do tekstu)

- `figures/uzup_znane_nowe_pola.pdf` (5.14)
- `figures/uzup_eksperymenty_B_test.pdf` (5.17, już z 3 ziarnami B2)
- `figures/dane_augmentacja.pdf` (3.8, z wierszem geom_scale; skopiowany z `outputs/figures/`)
