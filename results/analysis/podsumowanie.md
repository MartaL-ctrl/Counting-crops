# Podsumowanie wyników (stan na 28.11.2026)

Szkic rozdziału „Wyniki” i źródło slajdów na referat (7.12). Każda sekcja: **po co**, **co zrobione**,
**tabela/rysunek** (co pokazuje i jak go czytać), **wniosek** (1–2 zdania do pracy). Wnioski są szkicem do
przeredagowania własnymi słowami. Szczegóły i liczby pośrednie: `docs/dziennik.md`.

Wszystkie analizy czytają gotowe predykcje (`outputs/<run>/eval_<split>/predictions_<split>.csv`), niczego nie
trenują. Notebooki: `analysis/01…14`, tabele: `results/analysis/`, rysunki: `figures/` (każdy w PDF i PNG).

---

## 0. Pytanie badawcze i układ eksperymentu

**Pytanie:** czy liczenie kłosów pszenicy przez regresję mapy gęstości (CSRNet) jest dokładniejsze niż liczenie
detekcji (YOLO), gdy model trafia na pola, których nie widział w treningu; kiedy, gdzie i dlaczego modele się mylą.

**Dane:** GWHD 2021 (Zenodo v1.0), oficjalny podział GWC 2021, domeny (pola/kampanie) rozłączne między zbiorami:

| zbiór | obrazy | domeny | średnio kłosów | mediana rozmiaru kłosa |
|---|---|---|---|---|
| trening | 3657 | 18 | 44,8 | 70 px |
| walidacja | 1476 | 11 | 30,0 | 88 px |
| test | 1382 | 18 | 48,8 | 48 px |

Dlaczego oficjalny podział, a nie losowy: w praktyce (zawody, wdrożenie) model zawsze trafia na pole, którego
wcześniej nie widział. Taki test mierzy dokładność **i** przenoszenie na nowe warunki.

**Modele główne (reguły wyboru zapisane przed treningiem, test oceniony raz na model):**

| model | opis | ziarna na teście |
|---|---|---|
| CSRNet crop_only | VGG16 + sploty rozszerzone, wycinki 256 px, bez augmentacji, 60 epok | 3 |
| CSRNet geom_scale + cosine | + augmentacja skali 0,6–1,4, odbicie, obrót 90°; lr cosinusowy; 60 epok | 3 |
| **CSRNet 120 epok** (główny) | jw., 120 epok (reguła z 23.11 spełniona na walidacji) | 1 (+2 w toku) |
| **YOLO26m default** (główny) | augmentacje domyślne Ultralytics, imgsz 1024, próg pewności z walidacji 0,22 | 1 (+2 w toku) |
| YOLO26m geom | augmentacje wyrównane z CSRNet (skala, odbicia; bez mozaiki i HSV), próg 0,19 | 1 (+2 w toku) |

Miary: MAE, RMSE, bias (średni błąd ze znakiem; ujemny = zaniżanie), rMAE = MAE / średnia prawdziwa liczba kłosów,
grupy liczby kłosów ≤34 / 35–54 / >54 (tercyle zbioru uczącego). mAP raportowane osobno (tylko YOLO).

---

## 1. Spójność danych i predykcji (notebook 01)

**Po co:** zanim cokolwiek porównamy, wszystkie modele muszą mieć predykcje dla tych samych zdjęć z tymi samymi
liczbami referencyjnymi.

**Tabela:** `spojnosc_predykcji.csv`: wynik kontroli (liczba wierszy, nazwy, kolejność, `true_count` zgodne
z adnotacjami w ZIP, grupy, brak NaN) dla każdego modelu i podziału. Zbiorcze tabele `predykcje_{validation,test}.csv`
(jeden wiersz na zdjęcie, kolumna na model) są wejściem wszystkich dalszych notebooków.

**Wniosek:** wszystkie kontrole przeszły. Test ma **1382** zdjęcia (wcześniej używana kopia z Hugging Face miała
1381, bo brakowało jednego obrazu CIMMYT_1). W teście jest para bajtowo identycznych zdjęć (Terraref_2), zostawiona.

---

## 2. Trywialny baseline (notebook 02)

**Po co:** punkt odniesienia „zgaduję bez patrzenia na zdjęcie”: dla każdego zdjęcia przewiduję średnią liczbę
kłosów ze zbioru uczącego (44,76). Model, który nie bije tego wyniku, niczego się nie nauczył.

**Tabela:** `baseline.csv`, `porownanie_z_baseline.csv`.

| MAE | walidacja | test | test: zysk względem baseline |
|---|---|---|---|
| baseline (średnia treningu) | 19,12 | 21,63 | — |
| CSRNet crop_only (3 ziarna) | 3,85 | 15,26 | −29% |
| CSRNet geom_scale + cosine (3 ziarna) | 3,28 | 17,65 | −18% |
| CSRNet 120 epok | 2,93 | 18,55 | −14% |
| YOLO26m default | 2,68 | 9,71 | −55% |
| YOLO26m geom | 2,72 | 9,13 | −58% |

**Wniosek:** na walidacji wszystkie modele zmniejszają błąd względem zgadywania średniej o 80–86%, na teście CSRNet
tylko o 14–29%, a YOLO o 55–58%. Przejście na nowe pola dużo bardziej szkodzi CSRNet.

---

## 3. Jak YOLO liczy kłosy (sprawdzenie ustawień, bez notebooka)

**Po co:** liczba kłosów z detektora zależy od ustawień, które trzeba podać w „Metodzie”.

**Wynik (oba warianty YOLO26m):** głowica one-to-many + zewnętrzne NMS (tryb domyślny, nie tryb bez NMS);
IoU w NMS 0,5 przy liczeniu (0,7 przy mAP i wyborze `best.pt`); imgsz 1024; próg pewności wybrany na walidacji
(najmniejsze MAE, siatka 0,05–0,95): 0,22 default, 0,19 geom; `max_det` 1000.

**Wniosek:** próg pewności to jedyny parametr „dostrajający” liczenie YOLO i jest dobrany tylko na walidacji.

---

## 4. Krzywe uczenia CSRNet i trening 120 epok (notebook 03)

**Po co:** czy CSRNet nie przegrywa po prostu dlatego, że był niedotrenowany?

**Rysunki:**
- `krzywe_uczenia_csrnet.png`: MAE walidacyjne co 2 epoki i strata treningowa, crop_only i geom_scale + cosine,
  po 3 ziarna. Czytać: czy krzywa walidacyjna jeszcze spada pod koniec, czy się wypłaszcza.
- `krzywe_uczenia_csrnet_ep120.png`: 120 epok vs średnia 3 ziaren 60 epok, plus harmonogram lr.

**Tabele:** `krzywe_uczenia_trend.csv` (trend w oknach po 10 epok), `tabela_ep60_vs_ep120.csv`.

| walidacja | 60 epok (3 ziarna) | 120 epok |
|---|---|---|
| najlepsze MAE | 3,28 ± 0,05 | **2,93** (epoka 84) |
| średnia 5 ostatnich ocen | 3,65 ± 0,05 | **3,17** |
| MAE >54 | 11,51 | 10,83 |
| **test MAE** | 17,65 | **18,55** |

**Wniosek:** przy 60 epokach CSRNet był niedotrenowany (reguła zapisana przed treningiem: oba kryteria spełnione,
poprawa ok. 7 odchyleń między ziarnami), więc 120 epok to główny CSRNet. **Poprawa na walidacji nie przeniosła się
na test**: 120 epok jest na teście nawet trochę gorsze (o 0,36 MAE, 95% CI [0,12; 0,60] w parach zdjęć).

---

## 5. Walidacja źle przewiduje test (obserwacja do Dyskusji)

**Po co:** na teście kolejność wariantów CSRNet jest odwrotna niż na walidacji (walidacja: geom_scale + cosine
3,28 < crop_only 3,85; test: 17,65 > 15,26). Sprawdziłyśmy, czy inna miara walidacyjna przewidziałaby test.

**Wynik:** MAE zbalansowane po grupach i MAE uśrednione po domenach nadal wskazują zły wariant. Średni błąd względny
na zdjęcie wskazałby dobrze, ale **nie wolno go teraz przyjąć jako reguły**, bo znaleziony po obejrzeniu testu.

**Wniosek:** walidacja i test to inne kontynenty i inne rozkłady (walidacja: 78% zdjęć ≤34 kłosów, kłosy 88 px;
test: 38% >54, kłosy 48 px). To znany problem wyboru modelu przy przesunięciu domen.

---

## 6. Rysunki objaśniające (notebook 04)

**Po co:** do rozdziału „Metoda” i slajdów; tłumaczą dwa pojęcia, bez których wyniki są niezrozumiałe.

- `objasnienie_mapa_gestosci.png`: zdjęcie z ramkami → punkty (środki ramek) → mapa gęstości (jądro Gaussa σ = 10 px).
  Suma mapy = liczba kłosów (11,00 przy 11 kłosach).
- `objasnienie_nasycenie.png`: „sufit” CSRNet bez augmentacji skali. Na walidacji crop_only przewiduje maks. 108,7,
  a na 29 zdjęciach z >100 kłosami średnio 85,8 przy prawdziwych 132,1. Z augmentacją skali: 113,5 i MAE 18,8 zamiast 46,3.

**Wniosek:** CSRNet trenowany na małych wycinkach bez zmiany skali nie przewiduje więcej niż ok. 110–120 kłosów;
augmentacja skali usuwa ten sufit.

---

## 7. Rozrzut predykcji na teście (notebook 05)

**Po co:** zobaczyć każde zdjęcie z osobna, a nie tylko średnią.

**Rysunki:** `rozrzut_test_csrnet_vs_yolo.png` (jeden wykres), `rozrzut_test_panele.png` (crop_only, 120 epok, YOLO
obok siebie). Oś X: prawdziwa liczba kłosów, oś Y: przewidziana; linia y = x = idealnie. Punkty pod linią = zaniżanie.

**Wniosek:** YOLO trzyma się blisko przekątnej (maks. predykcja 148). CSRNet ma dwa wzory katastrofalnych błędów,
których YOLO nie ma: **zapaść** (117 zdjęć z >40 kłosami przewidziane poniżej 15, w 110 przypadkach KSU) i
**fałszywe zliczenia** na prawie pustych zdjęciach Terraref (0–15 kłosów → 90–320). crop_only ma sufit ok. 120.

---

## 8. Błąd w przedziałach liczby kłosów (notebook 06)

**Po co:** odpowiedź na pytanie „od ilu kłosów modele zaczynają się mylić?”. Przedziały (co 20, ≥120 razem)
ustalone na podstawie samych liczebności, przed policzeniem błędów.

**Rysunek:** `bledy_w_przedzialach_test.png`: MAE, rMAE i bias w 7 przedziałach, 4 modele.
**Tabele:** `bledy_w_przedzialach_{test,validation}.csv`.

| rMAE (test) | 20–39 | 40–59 | 60–79 | 80–99 | 100–119 | ≥120 |
|---|---|---|---|---|---|---|
| YOLO26m default | 23% | 19% | 17% | 15% | 16% | 21% |
| CSRNet crop_only | 26% | 26% | 29% | 30% | 32% | 35% |
| CSRNet 120 epok | 34% | 36% | 39% | 29% | 17% | 21% |

**Wniosek:** błąd względny YOLO jest prawie stały (15–23%) w całym zakresie, więc nie ma progu, od którego zaczyna
rosnąć. CSRNet bez augmentacji skali traci tym więcej, im gęstszy łan (sufit). Wszystkie modele zaniżają w najgęstszych
łanach (ok. −28 kłosów przy ≥120). Najwyższy błąd CSRNet 120 epok w 20–79 to efekt pól (KSU), nie gęstości.

---

## 9. Bland–Altman (notebook 07)

**Po co:** standardowy wykres zgodności dwóch metod pomiaru: różnica (model − prawda) względem średniej z obu.
Pokazuje średni błąd (bias), granice zgodności (gdzie mieści się 95% zdjęć) i czy błąd zależy od wielkości.

**Rysunek:** `bland_altman_test.png`. **Tabela:** `bland_altman_test.csv`.

| test | bias | granice zgodności | szerokość | nachylenie [95% CI] |
|---|---|---|---|---|
| CSRNet crop_only | −9,7 | [−44,7; 25,4] | 70 | −0,38 [−0,41; −0,35] |
| CSRNet 120 epok | −11,0 | [−64,7; 42,8] | 107 | +0,07 [−0,03; 0,19] |
| YOLO26m default | −8,3 | [−27,2; 10,7] | **38** | −0,15 [−0,17; −0,13] |

**Wniosek:** wszystkie modele średnio zaniżają o 8–11 kłosów, ale YOLO ma 2–3× węższe granice zgodności, czyli
dużo lepszą zgodność pojedynczych zdjęć. crop_only ma silny błąd proporcjonalny (sufit).

---

## 10. Domeny testowe (notebook 08)

**Po co:** które pola są trudne i czy trudność wynika z gęstości.

**Rysunek:** `domeny_test_rmae.png`: rMAE trzech modeli w 18 domenach, posortowanych według średniej liczby kłosów.
**Tabela:** `domeny_test.csv` (n, średnia liczba kłosów, kraj, faza, rozmiar kłosa, MAE/rMAE/bias).

**Wniosek:** **trudne ≠ gęste** (korelacja rang rMAE z gęstością −0,05 do −0,32). Najtrudniejsze są najrzadsze pola
Terraref (CSRNet 120 epok rMAE 106–145%, YOLO 47–77%) i średnio gęste KSU (CSRNet 69–77%). Najgęstsze UQ_8–UQ_10
są łatwe (13–18%). Wszystkie modele mają najłatwiej w NAU (5–9%).

---

## 11. Rozmiar kłosów (notebook 09)

**Po co:** kłosy w teście są mniejsze niż w treningu; czy to tłumaczy błędy?

**Rysunki:** `rozmiar_klosow_domeny.png` (wykresy pudełkowe rozmiaru kłosów w domenach, train vs test, z zaznaczonym
zakresem augmentacji skali); `rozmiar_vs_blad.png` (rozmiar względny domeny vs bias i rMAE).
**Tabela:** `rozmiar_klosow_domeny.csv`.

**Wniosek:** mediana kłosa w teście 48 px vs 70 px w treningu; 37% kłosów testowych jest mniejszych niż dolna granica
augmentacji skali (w treningu 6%). Mimo to **rozmiar nie tłumaczy błędu** (|ρ| ≤ 0,28): UQ i Terraref mają podobnie
małe kłosy, a UQ jest łatwe, Terraref najtrudniejsze; KSU ma kłosy średniej wielkości.

---

## 12. Bootstrap w parach (notebook 10)

**Po co:** czy różnice między modelami są pewne, czy mogą wynikać z tego, które zdjęcia/pola trafiły do testu.
Różnica MAE na tych samych zdjęciach, 10 000 losowań: po zdjęciach i **po domenach** (losowanie całych pól).

**Tabela:** `bootstrap_pary_test.csv`.

| różnica MAE (po domenach) | wartość [95% CI] | istotna? |
|---|---|---|
| CSRNet 120 epok − YOLO default | +8,84 [+3,24; +14,91] | tak, w każdej grupie |
| CSRNet crop_only − YOLO default | +5,55 [+3,32; +7,90] | tak, w każdej grupie |
| CSRNet 120 epok − crop_only | +3,29 [−1,97; +8,33] | nie |
| YOLO default − geom | +0,58 [−0,20; +1,57] | nie |

**Wniosek:** przewaga YOLO nad CSRNet jest istotna także przy losowaniu całych pól. Różnice między wariantami tej
samej metody znikają po domenach, czyli zależą od tego, które pola trafiły do testu. Uzasadnienie metody:
Bouthillier i in. 2021 (dobór danych to największe źródło zmienności wyniku).

---

## 13. GAME i ujemna masa (notebook 11)

**Po co:** MAE sprawdza tylko sumę na zdjęciu. GAME(L) dzieli zdjęcie na 4^L kratek i sumuje błędy w kratkach,
więc karze model, który ma dobrą sumę „przypadkiem” (za dużo w jednym miejscu, za mało w innym). Ujemna masa:
czy mapa CSRNet ma ujemne wartości, które obniżają sumę.

**Tabele:** `game_{validation,test}.csv`, `ujemna_masa_{validation,test}.csv`.

| test | CSRNet 120 epok | YOLO default | stosunek |
|---|---|---|---|
| GAME(0) = MAE | 18,55 | 9,71 | 1,91 |
| GAME(1), 2×2 | 20,51 | 11,40 | 1,80 |
| GAME(2), 4×4 | 23,07 | 13,63 | 1,69 |
| GAME(3), 8×8 | 28,22 | 16,73 | 1,69 |

**Wniosek:** YOLO jest lepsze na każdym poziomie siatki (1,7–1,9×). Na walidacji przewaga YOLO rosła z drobniejszą
siatką (1,09 → 1,70), czyli dobra suma CSRNet częściowo wynikała ze znoszenia się błędów. Ujemna masa jest
pomijalna (0,5% masy na teście), nie tłumaczy zaniżania.

---

## 14. Galeria najpoważniejszych pomyłek (notebook 12)

**Po co:** zobaczyć, *co* model robi źle, a nie tylko *ile*. Reguła wyboru przed oglądaniem: po 5 najgorszych
zdjęć na model (maks. 2 z domeny), 2 dobre dla obu, 6 najgorszych Terraref.

**Rysunki:** `galeria_najgorsze_csrnet.png`, `galeria_najgorsze_yolo.png`, `galeria_dobre.png`, `galeria_terraref.png`.
Każdy wiersz: zdjęcie z ramkami z adnotacji | detekcje YOLO | mapa CSRNet nałożona na zdjęcie.
**Tabela:** `galeria_wybor.csv` (kolumna `obserwacja` do uzupełnienia).

**Wniosek:** Terraref: najgorsze zdjęcia są prześwietlone (jasność 158–206 vs mediana 120), a CSRNet pokrywa
plamkami **fakturę gleby** (grudki, pęknięcia); YOLO też, ale kilkanaście ramek zamiast setek. KSU: zielone,
słabo kontrastowe kłosy, mapa CSRNet całkowicie pusta (95 kłosów → 0), YOLO znajduje 84. Najgęstsze łany UQ:
obie metody zaniżają o 30–55 przez nachodzące na siebie kłosy.

---

## 15. Trzy hipotezy zaniżania i kalibracja (notebook 13)

**Po co:** wszystkie modele zaniżają, coraz mocniej w gęstych łanach. Skąd?

**Rysunek:** `hipoteza_h3_nachylenie.png`: proste regresji predykcja vs prawda (test, test bez KSU/Terraref,
walidacja), nachylenie z 95% CI. Linia przerywana = nachylenie 1 (brak zaniżania proporcjonalnego).
**Tabele:** `hipotezy_zanizania.csv`, `kalibracja_csrnet.csv`.

| hipoteza | co sprawdzone | wynik | wspierana? |
|---|---|---|---|
| H1: małe kłosy | korelacja rozmiaru z biasem domeny | ρ = −0,28 / +0,09 / +0,01 | nie |
| H2: zasłanianie (YOLO) | dopasowanie ramek, IoU ≥ 0,5 | gubi 41–43% zasłoniętych vs 31–32% pozostałych, ale zasłoniętych tylko 2–3% | częściowo, mały wkład |
| H3: ciągnięcie do średniej | nachylenie predykcja vs prawda | test: YOLO 0,82, CSRNet 120 epok 0,59, crop_only 0,55; wszystkie < 1 także na walidacji | tak, mocno |

**Kalibracja liniowa CSRNet** (mnożnik dobrany na walidacji, zastosowany na teście; odpowiednik progu YOLO):
120 epok ×1,036 → MAE 18,55 → 18,23; crop_only ×1,082 → 14,96 → 13,38 (gęste lepiej, rzadkie gorzej).

**Wniosek:** zaniżanie to głównie efekt „ciągnięcia do średniej” (nachylenie < 1 u wszystkich modeli). Prosta
kalibracja CSRNet poprawia gęste zdjęcia kosztem rzadkich i nie znosi przewagi YOLO (9,7).

---

## 16. Wpływ augmentacji (notebook 14)

**Po co:** augmentacja skali pomogła CSRNet na walidacji, ale na teście wariant z nią jest gorszy. Gdzie pomaga,
gdzie szkodzi?

**Rysunek:** `augmentacja_domeny.png`: zmiana MAE w każdej domenie testowej po dodaniu augmentacji (lewy panel:
CSRNet, średnia z 3 par ziaren z rozrzutem; prawy: YOLO geom − default, 1 ziarno). Ujemna = pomaga. Domeny
posortowane według rozmiaru kłosa. Uwaga: osie X mają różne skale.
**Tabele:** `augmentacja_walidacja.csv` (ablacja „jedna zmiana naraz”), `augmentacja_test.csv`, `augmentacja_domeny_test.csv`.

| walidacja, jedna zmiana względem crop_only | MAE | MAE >54 |
|---|---|---|
| crop_only (3 ziarna) | 3,85 | 31,1 |
| thesis_aug (odbicie, jasność/kontrast) | 3,91 | 32,0 |
| **geom_scale** | **3,13** | **12,3** |
| cosine | 4,19 | 34,0 |
| crop384 | 3,94 | 30,3 |
| box_kernel | 4,26 | 29,2 |

**Wniosek:** na walidacji pomaga tylko augmentacja ze skalą, prawie wyłącznie na gęstych zdjęciach. Na teście
pomaga w gęstych łanach UQ (−9 do −16 kłosów MAE), a szkodzi w KSU (+6 do +15) i Terraref (+5, +12), we wszystkich
3 parach ziaren. Związek z rozmiarem kłosów **nie potwierdzony** (domeny z najmniejszymi kłosami zyskały najwięcej).

---

## 16a. Rozdzielenie augmentacji skali i cosinusa (notebook 15, analiza po fakcie)

**Po co:** `geom_scale + cosine` to dwie zmiany naraz względem crop_only. Układ 2 × 2 (seed 42; checkpointy
`geom_scale` i `cosine` z serii wariantów, ocenione na teście jednorazowo, post hoc) rozdziela ich wpływ.

**Tabele:** `aug_vs_cos_{validation,test}.csv`, `aug_vs_cos_efekty.csv`.

| test MAE | stały lr | cosinus |
|---|---|---|
| bez augmentacji | 14,96 | 16,49 |
| geom_scale | 17,13 | 18,19 |

| efekt (test) | MAE [95% CI po zdjęciach] | po domenach | walidacja |
|---|---|---|---|
| augmentacja skali | +1,94 [1,23; 2,64] | [−2,67; 6,09] | −0,78 |
| cosinus | +1,30 [1,08; 1,51] | [0,18; 2,60] | +0,28 |
| interakcja | −0,46 | [−1,94; 0,88] | −0,28 |

**Wniosek:** pogorszenie na teście to suma dwóch niezależnych efektów: augmentacja skali (ok. +1,9 kłosa; zysk w gęstych
polach UQ −10,9, strata w KSU +12,5 i Terraref +5,8) i harmonogram cosinusowy (ok. +1,3, szkodzi prawie we wszystkich
polach). Cosinus nie obniżył MAE ani na walidacji, ani na teście; dawał tylko stabilniejsze ostatnie epoki.

---

## 16b. Koszt obliczeniowy obu metod

**Po co:** czy lepszy wynik YOLO „kosztuje” więcej obliczeń.

**Tabele:** `koszt_trening.csv` (czasy z logów), `koszt_pomiar.csv` (parametry, GFLOPs i czas wnioskowania;
`measure_cost.py`, **do zmierzenia na T4 w Colabie**).

| | CSRNet | YOLO26m |
|---|---|---|
| parametry | 16,3 M (z tego 7,6 M frontend VGG16) | 20,4 M (po złączeniu warstw; 21,8 M w wersji treningowej) |
| GFLOPs na zdjęcie 1024×1024 | ok. 866 | ok. 175 |
| trening (T4), jeden przebieg | 6,3–7,0 h (60 epok); 13,2 h (120 epok) | 4,8–6,4 h (39–64 epok, wczesne zatrzymanie) |
| czas epoki (mediana, T4) | ok. 390 s | ok. 400–440 s |
| wnioskowanie na zdjęcie (T4) | *do zmierzenia* | *do zmierzenia* |

Kontrolnie (GTX 1050 Ti na laptopie, 1 zdjęcie, nie do raportu): CSRNet ok. 410 ms, YOLO ok. 125 ms sama sieć.

**Wniosek (szkic):** YOLO ma trochę więcej parametrów, ale na zdjęciu 1024×1024 wykonuje ok. 5× mniej operacji niż
CSRNet (CSRNet liczy splotami VGG16 w pełnej rozdzielczości), a trening obu trwa podobnie. Lepszy wynik YOLO nie
kosztuje więc więcej obliczeń. Uwaga: czasy treningu nie są wprost porównywalne (CSRNet uczy się na wycinkach 256 px
i ocenia co 2 epoki, YOLO na całych zdjęciach i ocenia co epokę).

---

## 16c. Skala: GWHD a zbiory tłumów (do Dyskusji)

**Po co:** CSRNet i mapy gęstości powstały do liczenia tłumów. Ta tabela uzasadnia zdanie „gęsto w GWHD to nie gęsto
w tłumie”.

| zbiór | obrazy | rozdzielczość | średnio obiektów na obraz | maks. | źródło |
|---|---|---|---|---|---|
| GWHD 2021, trening | 3657 | 1024×1024 | 44,8 | 129 | adnotacje (policzone) |
| GWHD 2021, test | 1382 | 1024×1024 | 48,8 | 190 | adnotacje (policzone) |
| ShanghaiTech Part A | 482 | różna | 501,4 | 3139 | MCNN [2], Tabela 1 (**do sprawdzenia**) |
| ShanghaiTech Part B | 716 | 768×1024 | 123,6 | 578 | MCNN [2], Tabela 1 (**do sprawdzenia**) |

Rozmiar obiektu w GWHD: mediana √(pole ramki) 70 px w treningu, 48 px w teście (kłos zajmuje kilkadziesiąt pikseli).

**Wniosek (szkic):** najgęstsze zdjęcie GWHD (190 kłosów) ma mniej obiektów niż średnie zdjęcie ShanghaiTech Part A
(ok. 500 osób), a kłosy mają po kilkadziesiąt pikseli, więc da się je rozdzielić ramkami. Detekcja, która w gęstym
tłumie zawodzi, w GWHD nadal działa; to jedno z wyjaśnień, dlaczego mapy gęstości nie dały tu przewagi.

---

## 17. Porównanie z literaturą: CSNet (Li i in. 2024)

**Wynik:** CSNet podaje CSRNet MAE 5,88 i YOLOv8 8,96 (odwrotnie niż u mnie), ale na **losowym** podziale 80/10/10
(5206/651/652) i zdjęciach 512×512, więc ich test pochodzi z pól obecnych w treningu. Liczb nie da się porównać
wprost; to inne pytanie, nie błąd. Bezpośrednio sprawdzi to eksperyment known80 (sekcja 19).

---

## 18. Odpowiedź w trzech zdaniach (kiedy, gdzie, dlaczego modele się mylą)

1. **Kiedy:** wszystkie modele zaniżają tym bardziej, im gęstszy łan (nachylenie predykcja vs prawda 0,55–0,82),
   ale błąd względny YOLO jest prawie stały (15–23%), a CSRNet bez augmentacji skali ma sufit ok. 120 kłosów.
2. **Gdzie:** błędy zależą bardziej od pola niż od gęstości: najtrudniejsze są rzadkie, prześwietlone pola Terraref
   (fałszywe zliczenia gleby) i KSU z zielonymi kłosami (zapaść CSRNet), a nie najgęstsze pola.
3. **Dlaczego:** CSRNet gorzej przenosi się na nowe pola niż YOLO (zysk względem baseline'u 14–29% vs 55–58%),
   a poprawy widoczne na walidacji (augmentacja skali, dłuższy trening) nie przenoszą się na test, bo walidacja
   ma inne pola i inny rozkład liczby kłosów.

---

## 19. W toku (PLGrid) i co zrobić po wynikach

| zadania | co | reguła (zapisana przed startem) |
|---|---|---|
| YOLO26m default s43 (gotowy, walidacja), s44; geom s44 | 3 ziarna na wariant YOLO | średnia ± sd; default vs geom realne tylko gdy różnica > rozrzut ziaren; test wszystkich 6 naraz |
| CSRNet 120 epok s43, s44 | 3 ziarna głównego CSRNet | poprawa vs 60 epok realna, gdy > 2 sd; test obu naraz |
| YOLOv8m, YOLO11m (default, geom) | generacje YOLO | MAE łącznie i >54, osobno mAP; 1 ziarno = wynik wstępny |
| known80 (CSRNet 120 epok, YOLO default) | znane vs nowe pola | tabela 2×2 rMAE (metoda × znane/nowe) |
| countloss λ = 0,01 i 0,1 | kara za liczbę w stracie CSRNet | lepszy tylko gdy oba kryteria walidacyjne < odniesienia o > 2 × 0,05 |

Po wynikach: pobranie, wpis w dzienniku, sprawdzenie reguły, jednorazowy test, dopisanie do `analysis/common.py`,
ponowne uruchomienie notebooków 01–14 (05–07 mają na sztywno wybrane kolumny), średnie ± rozrzut z ziaren.

---

## 20. Do sprawdzenia / przetestowania (otwarte)

Eksperymenty i analizy:
- [ ] **Szersza augmentacja skali CSRNet** (od ×0,4 zamiast ×0,6): uzasadnienie z notebooka 09 (37% kłosów testowych
      poniżej zakresu). Uczciwie: notebook 14 nie wskazuje, żeby to naprawiło KSU/Terraref. Jedna zmiana, reguła na walidacji.
- [ ] **YOLO bez NMS** (`nms=False`, głowica one-to-one YOLO26) na tych samych wagach: najpierw tylko walidacja;
      sprawdza, czy NMS usuwa nachodzące kłosy (H2). Analiza dodatkowa.
- [x] Rozdzielenie augmentacji skali i cosinusa: zrobione 29.11 (sekcja 16a).
- [ ] Tabela kosztu: parametry i czasy treningu zrobione (sekcja 16b); **czas wnioskowania zmierzyć na T4** (`measure_cost.py`).
- [ ] Walidacja leave-domain-out (domeny wyłączone z treningu) – tylko jako kierunek dalszych prac (nowe treningi).
- [ ] Losowanie ważone gęstością w przedziałach co 20 kłosów (tercyle są już zbalansowane) – decyzja, czy w ogóle.
- [ ] Faster R-CNN – tylko jeśli zostanie dużo czasu GPU.
- [ ] Zestawienie skali: zrobione (sekcja 16c); **sprawdzić liczby ShanghaiTech w Tabeli 1 MCNN [2]** (strona artykułu niedostępna dla czatu).

Sprawdzenia formalne i źródła:
- [ ] Czy w Colabie było zainstalowane albumentations (linia „albumentations:” w logu treningu YOLO).
- [ ] Gulrajani i Lopez-Paz, „In Search of Lost Domain Generalization”, ICLR 2021 – sprawdzić przed cytowaniem.
- [ ] Bouthillier i in. 2021 – przeczytać samodzielnie (streszczenie, sekcja 2.2, zakończenie); rok i dane wydania MLSys.
- [ ] Formuła podziękowania dla PLGrid (`docs/plgrid.md`) – potwierdzić w Portalu PLGrid; numer grantu PLG/2026/020402.
- [ ] Szczegóły treningu CSRNet w CSNet (epoki, augmentacje), jeśli mają trafić do tekstu.
- [ ] Kolumna `obserwacja` w `galeria_wybor.csv`.
- [ ] Utokyo_3: możliwe niepełne adnotacje (31 → 64 na jednym zdjęciu, z wcześniejszej analizy) – wspomnieć lub sprawdzić.

---

## 21. Do zapisania w pracy (zebrane uwagi)

**Dane i Metoda:**
- Dlaczego oficjalny podział z nowymi polami (praktyka: nowe pole na zawodach/we wdrożeniu); losowy podział CSNet
  to inne pytanie, nie błąd.
- Liczba zdjęć testowych **1382** (nie 1381 ze starej kopii HF); para identycznych zdjęć w Terraref_2 zostawiona.
- Baseline liczony tylko z adnotacji uczących.
- Cztery ustawienia liczenia YOLO (sekcja 3); IoU 0,5 przy liczeniu vs 0,7 przy mAP.
- Augmentacje: porównanie praktyczne (default) i wyrównane (geom); różnice, których nie da się wyrównać
  (obrót 90°, wycinek 256 vs obraz 1024, pomniejszanie, kłosy przy brzegu, drobne albumentations) – `docs/yolo_wybor.md`.
- Sprzęt: część treningów T4 (Colab), część A100 (PLGrid, Athena); ta sama biblioteka i ustawienia, inny GPU
  i Python (3.13.16 vs 3.13.5). Każdy trening ma zapisany commit (`git_commit.txt`).
- Przy patience 15 długość treningu YOLO zależy od ziarna (20–64 epok; seed 43 default: `best.pt` z 5. epoki).
- Reguły decyzji zapisywane przed treningiem; test oceniany raz na model, po decyzji, niezależnie od wyniku.
- Podziękowanie dla PLGrid (ACK Cyfronet AGH, grant PLG/2026/020402).

**Wyniki:**
- Zdanie o baseline'ie (sekcja 2) i trzy zdania z sekcji 18.
- Wynik 120 epok: lepszy na walidacji, gorszy na teście – raportowany zgodnie z regułą, decyzja się nie zmienia.
- Kalibracja i wyrównana augmentacja YOLO jako „porównanie wyrównane” (analizy dodatkowe).

**Dyskusja i ograniczenia:**
- Walidacja źle przewiduje kolejność modeli na teście (przesunięcie domen); rMAE wskazałoby dobrze, ale
  znalezione po teście, więc tylko obserwacja.
- Hipoteza: dłuższy trening mocniej dopasowuje CSRNet do domen uczących (do potwierdzenia na ziarnach 43/44).
- Nachylenie < 1 może częściowo wynikać z błędu adnotacji (błąd w zmiennej objaśniającej rozmywa nachylenie).
- Możliwe przyczyny ciągnięcia do średniej: strata MSE, rozkład treningu (średnio 45 kłosów), małe wycinki 256 px.
- H2 dla CSRNet niesprawdzalna tą metodą (brak ramek); „pominięte” w H2 obejmuje też ramki przesunięte (IoU < 0,5).
- GAME: plamka σ = 10 px może przechodzić przez granice kratek (lekko zawyża GAME CSRNet przy L = 3).
- Bland–Altman: granice ±1,96 SD zakładają rozkład zbliżony do normalnego; CSRNet ma długie ogony.
- Bootstrap mierzy niepewność doboru zdjęć/pól, nie losowości treningu (część modeli po 1 ziarnie na teście).
- known80: sąsiednie wycinki tego samego zdjęcia mogą trafić do treningu i testu znanych pól.
- Kalibracja: walidacja ma tylko 54 zdjęcia >54 kłosów.
- Jedno σ (10 px) i jądro Gaussa bez analizy wrażliwości; brak losowania hiperparametrów; jeden stały test.
- Porównanie z CSNet (sekcja 17) i odpowiedź na hipotezę z zakresem ważności („w badanym zakresie i dla tych implementacji”).
