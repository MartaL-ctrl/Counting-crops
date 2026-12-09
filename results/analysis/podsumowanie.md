# Podsumowanie wyników (stan na 30.11.2026, komplet modeli)

Szkic rozdziału „Wyniki” i „Dyskusja” oraz źródło slajdów na referat (7.12). Każda sekcja: **po co**, **tabela/rysunek**
(co pokazuje i jak go czytać), **wniosek** (1–2 zdania do pracy, szkic do przeredagowania własnymi słowami).
Szczegóły: `docs/dziennik.md` (dzień po dniu) i `docs/raport_eksperymenty.md`, sekcja 13 (eksperymenty, reguły, decyzje).
Poprzednia wersja tego pliku (przed wynikami z PLGrid): `podsumowanie_wersja_2026-11-29.md`.

Analizy czytają gotowe predykcje (`outputs/<run>/eval_<split>/predictions_<split>.csv`), niczego nie trenują.
Notebooki: `analysis/01…16`, tabele: `results/analysis/`, rysunki: `figures/` (każdy w PDF i PNG).

---

## A. Najważniejsze wnioski (na slajd i do zakończenia)

1. **Na nowych polach YOLO26m liczy kłosy ok. 1,8 raza dokładniej niż CSRNet:** MAE 9,8 ± 1,3 vs 17,7 ± 0,8 (3 ziarna
   każdej metody; 1382 zdjęcia testowe). Różnica +8,0 kłosa, 95% CI po domenach [+3,1; +13,3], istotna w każdej grupie liczby kłosów.
2. **Przewaga pochodzi z części pól.** W 7 z 18 domen (KSU, Terraref, Ukyoto_1) CSRNet jest gorszy we wszystkich ziarnach;
   w pozostałych 11 domenach obie metody są równie dobre (MAE 7,1 vs 7,5). Te 7 pól ma miękkie, mało ostre zdjęcia, a do tego
   zielone kłosy (KSU, Ukyoto_1) albo prześwietloną glebę (Terraref); gęstość i rozmiar kłosów ich nie wyróżniają (sekcja 10a).
   Obserwacja po fakcie, nie test hipotezy.
3. **CSRNet ma dwa wzory katastrofalnych błędów, których YOLO prawie nie ma:** zapaść na zielonych kłosach KSU (80–117 zdjęć
   z > 40 kłosami przewidzianych poniżej 15) i fałszywe zliczenia gleby na prześwietlonych zdjęciach Terraref. Oba na każdym ziarnie.
4. **Na znanych polach metody są równe, na nowych nie:** CSRNet rMAE 7,3%, YOLO 9,6% z progiem z oficjalnej walidacji
   i 7,2% z progiem dobranym na znanych polach (A7). Na nowych polach CSRNet 37,6% vs YOLO 24,2%: CSRNet traci przy
   przejściu na nowe pola wyraźnie więcej. To godzi mój wynik z literaturą (CSNet: losowy podział).
5. **Walidacja nie przewiduje testu dla CSRNet:** kolejność 7 wariantów CSRNet na walidacji jest prawie odwrotna niż na teście
   (korelacja rang −0,82). Poprawki widoczne na walidacji (augmentacja skali, 120 epok) nie poprawiają testu.
6. **Wszystkie modele zaniżają w gęstych łanach** (nachylenie predykcja vs prawda 0,55–0,88 < 1); rozmiar kłosów i zasłanianie
   tego nie tłumaczą, najlepiej pasuje „ciągnięcie do średniej”.
7. **YOLO nie kosztuje więcej:** ok. 5 × mniej operacji i 2,7 × szybsze liczenie (62 vs 171 ms na zdjęcie, T4).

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

**Modele (reguły wyboru zapisane przed treningiem, test oceniony raz na model):**

| model | opis | ziarna |
|---|---|---|
| CSRNet crop_only | VGG16 + sploty rozszerzone, wycinki 256 px, bez augmentacji, 60 epok, stały lr | 3 |
| CSRNet geom_scale + cos | + skala 0,6–1,4, odbicie, obrót 90°; lr cosinusowy; 60 epok | 3 |
| **CSRNet 120 epok** (główny) | jw., 120 epok (reguła spełniona na walidacji, potwierdzona na 3 ziarnach) | 3 |
| **YOLO26m default** (główny) | augmentacje domyślne Ultralytics, imgsz 1024, próg pewności z walidacji | 3 |
| YOLO26m geom (kontrola) | augmentacje wyrównane z CSRNet (skala, odbicia; bez mozaiki i HSV) | 3 |
| YOLOv8m, YOLO11m | default i geom, poza tym jak YOLO26m | 1 |
| CSRNet + kara za liczbę | λ = 0,01 / 0,1 / 1 | 1 |
| known80 | CSRNet 120 epok i YOLO26m default na 80% treningu | 1 |
| CSRNet geom_scale, cosine | modele z serii wariantów do układu 2 × 2 (analiza po fakcie) | 1 |

Miary: MAE, RMSE, bias (średni błąd ze znakiem; ujemny = zaniżanie), rMAE = MAE / średnia prawdziwa liczba kłosów,
grupy liczby kłosów ≤34 / 35–54 / >54 (tercyle zbioru uczącego). mAP raportowane osobno (tylko YOLO).

**Analizy pojedynczych zdjęć** (sekcje 7–15: rozrzut, przedziały, Bland–Altman, domeny, GAME, galeria, hipotezy) zrobiłam na
„reprezentantach” z seedem 42 (CSRNet 120 epok, YOLO26m default). Sekcja 19 sprawdza, czy ich wnioski trzymają się na ziarnach 43 i 44.

---

## 1. Spójność danych i predykcji (notebook 01)

**Po co:** wszystkie modele muszą mieć predykcje dla tych samych zdjęć z tymi samymi liczbami referencyjnymi.

**Tabela:** `spojnosc_predykcji.csv` (kontrole dla 25 modeli × 2 podziały), zbiorcze `predykcje_{validation,test}.csv`
(jeden wiersz na zdjęcie, kolumna na model; wejście dalszych notebooków).

**Wniosek:** wszystkie kontrole przeszły. Test ma **1382** zdjęcia (stara kopia z Hugging Face miała 1381, bez jednego
obrazu CIMMYT_1). W teście jest para bajtowo identycznych zdjęć (Terraref_2), zostawiona.

---

## 2. Trywialny baseline (notebook 02)

**Po co:** punkt odniesienia „zgaduję bez patrzenia na zdjęcie”: dla każdego zdjęcia średnia liczba kłosów ze zbioru uczącego (44,76).

**Tabele:** `baseline.csv`, `porownanie_z_baseline.csv`.

| MAE (średnia ± sd z ziaren) | walidacja | test | test: zysk względem baseline |
|---|---|---|---|
| baseline (średnia treningu) | 19,12 | 21,63 | — |
| CSRNet crop_only | 3,85 ± 0,12 | 15,26 ± 0,32 | −29% |
| CSRNet geom_scale + cos (60 ep.) | 3,28 ± 0,05 | 17,65 ± 0,48 | −18% |
| **CSRNet 120 epok** | 2,94 ± 0,01 | **17,73 ± 0,77** | −18% |
| **YOLO26m default** | 2,66 ± 0,11 | **9,77 ± 1,33** | −55% |
| YOLO26m geom | 2,69 ± 0,08 | 9,65 ± 0,46 | −55% |

**Wniosek:** na walidacji wszystkie modele zmniejszają błąd względem zgadywania średniej o 80–86%, na teście CSRNet
tylko o 18–29%, a YOLO o 55%. Przejście na nowe pola dużo bardziej szkodzi CSRNet.

---

## 3. Jak YOLO liczy kłosy (sprawdzenie ustawień)

Głowica one-to-many + zewnętrzne NMS (tryb domyślny); IoU w NMS 0,5 przy liczeniu (0,7 przy mAP i wyborze `best.pt`);
imgsz 1024; próg pewności wybrany na walidacji (najmniejsze MAE, siatka 0,05–0,95), osobno dla każdego treningu
(YOLO26m default 0,22 / 0,27 / 0,20; geom 0,19 / 0,19 / 0,18); `max_det` 1000.

**Wniosek:** próg pewności to jedyny parametr „dostrajający” liczenie YOLO i jest dobrany tylko na walidacji.

---

## 4. Krzywe uczenia CSRNet i trening 120 epok (notebook 03)

**Po co:** czy CSRNet nie przegrywa dlatego, że był niedotrenowany?

**Rysunki:** `krzywe_uczenia_csrnet.png` (60 epok, crop_only i geom_scale + cos, po 3 ziarna);
`krzywe_uczenia_csrnet_ep120.png` (120 vs 60 epok, po 3 ziarna, kółka = najlepsza epoka każdego ziarna; harmonogram lr).
**Tabele:** `krzywe_uczenia_trend.csv`, `tabela_ep60_vs_ep120.csv`.

| | 60 epok (3 ziarna) | 120 epok (3 ziarna) |
|---|---|---|
| najlepsze MAE wal. | 3,280 ± 0,052 | **2,942 ± 0,012** (epoki 84 / 88 / 94) |
| średnia 5 ostatnich ocen | 3,645 ± 0,047 | **3,160 ± 0,043** |
| MAE wal. > 54 | 11,5 ± 1,7 | 9,9 ± 0,8 |
| **MAE test** | 17,65 ± 0,48 | 17,73 ± 0,77 |

**Wniosek:** przy 60 epokach CSRNet był niedotrenowany na walidacji (poprawa 0,34 ≈ 7 odchyleń między ziarnami, reguła
spełniona), więc 120 epok to główny CSRNet. **Na teście dłuższy trening niczego nie zmienił** (różnica +0,08, 95% CI po
domenach [−1,16; +1,26]). Wcześniejsze „120 epok gorsze na teście” (seed 42) było cechą jednego ziarna.

---

## 5. Walidacja nie przewiduje testu (do Dyskusji)

**Rysunek:** `komplet_mae_warianty.png`: MAE wszystkich modeli na walidacji (lewy panel) i teście (prawy); kreska = średnia,
kropki = ziarna. Czytać: czy kolejność wierszy po lewej i po prawej jest taka sama.

**Wynik:** korelacja rang MAE walidacja–test między wariantami: CSRNet **−0,82** (7 wariantów), YOLO +0,89 (6).
Przykład: na walidacji CSRNet crop_only (3,85) i cosine (4,19) są najgorsze, a na teście najlepsze wśród CSRNet
(15,26 i 16,49). Inne miary walidacyjne (zbalansowane po grupach, po domenach) też wskazują zły wariant; rMAE wskazałoby
dobrze, ale znalezione po obejrzeniu testu, więc to tylko obserwacja.

**Wniosek:** walidacja (11 domen, 78% zdjęć ≤ 34 kłosów, kłosy 88 px) nie zawiera pól podobnych do KSU i Terraref, gdzie
CSRNet się myli. Przy przesunięciu domen wybór modelu na walidacji jest zawodny, a dla CSRNet był wręcz odwrotny.

---

## 6. Rysunki objaśniające (notebook 04)

- `objasnienie_mapa_gestosci.png`: zdjęcie z ramkami → punkty (środki ramek) → mapa gęstości (jądro Gaussa σ = 10 px).
  Suma mapy = liczba kłosów (11,00 przy 11 kłosach).
- `objasnienie_nasycenie.png`: „sufit” CSRNet bez augmentacji skali. Na walidacji crop_only przewiduje maks. 108,7,
  a na 29 zdjęciach z > 100 kłosami średnio 85,8 przy prawdziwych 132,1. Z augmentacją skali: 113,5 i MAE 18,8 zamiast 46,3.

**Wniosek:** CSRNet trenowany na małych wycinkach bez zmiany skali nie przewiduje więcej niż ok. 110–120 kłosów;
augmentacja skali usuwa ten sufit.

---

## 7. Rozrzut predykcji na teście (notebook 05; seed 42)

**Rysunki:** `rozrzut_test_csrnet_vs_yolo.png`, `rozrzut_test_panele.png` (crop_only, 120 epok, YOLO). Oś X: prawdziwa
liczba kłosów, oś Y: przewidziana; linia y = x = idealnie; punkty pod linią = zaniżanie.

**Wniosek:** YOLO trzyma się blisko przekątnej (maks. predykcja 130–164 w trzech ziarnach). CSRNet ma dwa wzory
katastrofalnych błędów: **zapaść** (80–117 zdjęć z > 40 kłosami przewidzianych poniżej 15, prawie wyłącznie KSU) i
**fałszywe zliczenia** na prawie pustych zdjęciach Terraref (predykcje do 320–336). crop_only ma sufit ok. 110–130.

---

## 8. Błąd w przedziałach liczby kłosów (notebook 06; seed 42)

**Rysunek:** `bledy_w_przedzialach_test.png` (MAE, rMAE i bias w 7 przedziałach ustalonych przed policzeniem błędów).
**Tabele:** `bledy_w_przedzialach_{test,validation}.csv`.

| rMAE (test) | 20–39 | 40–59 | 60–79 | 80–99 | 100–119 | ≥120 |
|---|---|---|---|---|---|---|
| YOLO26m default | 23% | 19% | 17% | 15% | 16% | 21% |
| CSRNet crop_only | 26% | 26% | 29% | 30% | 32% | 35% |
| CSRNet 120 epok | 34% | 36% | 39% | 29% | 17% | 21% |

**Wniosek:** błąd względny YOLO jest prawie stały (15–23%), więc nie ma progu, od którego zaczyna rosnąć. CSRNet bez
augmentacji skali traci tym więcej, im gęstszy łan (sufit). Wszystkie modele zaniżają w najgęstszych łanach (ok. −28
kłosów przy ≥ 120). Najwyższy błąd CSRNet 120 epok w 20–79 to efekt pól (KSU), nie gęstości.

---

## 9. Bland–Altman (notebook 07; seed 42, szerokości dla wszystkich ziaren z notebooka 16)

**Rysunek:** `bland_altman_test.png`. **Tabela:** `bland_altman_test.csv`.

| test | bias (3 ziarna) | szerokość granic zgodności (3 ziarna) | nachylenie trendu (seed 42) |
|---|---|---|---|
| CSRNet crop_only | −9,5 do −12,0 | 65–72 | −0,38 [−0,41; −0,35] |
| CSRNet 120 epok | −8,4 do −11,0 | 103–107 | +0,07 [−0,03; 0,19] |
| YOLO26m default | −4,3 do −8,3 | 38–53 | −0,15 [−0,17; −0,13] |

**Wniosek:** wszystkie modele średnio zaniżają, ale YOLO ma ok. 2–3 × węższe granice zgodności, czyli dużo lepszą zgodność
pojedynczych zdjęć. crop_only ma silny błąd proporcjonalny (sufit).

---

## 10. Domeny testowe (notebooki 08 i 16)

**Rysunki:** `domeny_test_rmae.png` (seed 42, trzy modele) i **`komplet_domeny_ziarna.png`** (CSRNet 120 epok vs YOLO26m
default, średnia i min–max z 3 ziaren; domeny posortowane według gęstości).
**Tabele:** `domeny_test.csv`, `komplet_domeny_ziarna.csv`.

**Wniosek:** **trudne ≠ gęste.** Najtrudniejsze są najrzadsze pola Terraref (rMAE CSRNet 98–148%, YOLO 45–80%) i średnio
gęste KSU (CSRNet 48–74%, YOLO 23–30%). W 7 domenach (KSU_1–4, Terraref_1–2, Ukyoto_1) CSRNet jest gorszy we wszystkich
ziarnach. W pozostałych 11 domenach (717 zdjęć) metody są porównywalne: MAE CSRNet 7,13 ± 0,23, YOLO 7,49 ± 0,55;
w CIMMYT_2, CIMMYT_3, ARC_1 i UQ_9 CSRNet ma średnio niższe rMAE.

---

## 10a. Czym różnią się pola, w których YOLO wygrywa (notebook 17; analiza po fakcie)

**Po co:** w 7 domenach (KSU_1–4, Terraref_1–2, Ukyoto_1) CSRNet jest dużo gorszy od YOLO, w 11 pozostałych porównywalny.
Szukam cech zdjęć, które odróżniają te grupy. Podział wybrany po obejrzeniu testu, 18 domen: to wskazówki, nie dowód.

**Rysunki:** `domeny_cechy_vs_przewaga.png` (cecha domeny vs przewaga YOLO = rMAE CSRNet − rMAE YOLO, 3 ziarna),
`domeny_cechy_grupy.png` (rozkład cech: trening / porównywalne / KSU / Terraref / Ukyoto_1),
**`domeny_wycinki_ostrosc.png`** (wycinek 256 px w pełnej rozdzielczości z każdej domeny; dobry na slajd).
**Tabele:** `domeny_cechy_obrazu.csv`, `domeny_cechy_korelacje.csv`, `domeny_cechy_wewnatrz.csv`, `cechy_zdjec.csv`.

| cecha (mediana domen) | YOLO wyraźnie lepszy (7) | porównywalne (11) | trening | ρ z przewagą YOLO |
|---|---|---|---|---|
| **ostrość** (wariancja laplasjanu) | **164–630** | **1621–3929** | 915 (domeny: 113–2995) | **−0,61** |
| zieloność kłosów (ExG w ramkach) | 0,20 (KSU 0,19–0,26; Ukyoto 0,31) | 0,11 | 0,14 | +0,29 |
| prześwietlone piksele | Terraref 4,6% i 21% | 0,2–6,4% | 0,17% | −0,27 |
| średnio kłosów / rozmiar kłosa / jasność | podobne | podobne | – | −0,11 / −0,03 / +0,04 |
| kraj, faza rozwoju | US, Japonia; post-flowering, filling, ripening | też post-flowering (CIMMYT, NAU_2, UQ_11) | Europa | – |

**Wewnątrz trudnych domen** (korelacja cechy zdjęcia z błędem ze znakiem, 3 ziarna):
- Terraref (zawyżanie): jaśniejsze, bardziej prześwietlone zdjęcie → większe fałszywe zliczenia CSRNet (ρ = 0,57; YOLO 0,23);
- KSU (zaniżanie): bardziej rozmyte zdjęcie → silniejsza zapaść CSRNet (ρ = 0,46; YOLO 0,20); kłosy bardziej zielone od tła →
  silniejsze zaniżanie CSRNet (ρ = −0,42; YOLO −0,22).

**Wniosek (szkic):** pola, w których YOLO wygrywa, nie są gęstsze ani nie mają mniejszych kłosów, tylko mają **miękkie, mało
ostre zdjęcia** (wszystkie 7 poniżej 650, wszystkie 11 pozostałych powyżej 1600) i do tego jeden z dwóch problemów: **zielone kłosy
podobne do liści** (KSU, Ukyoto_1: zaniżanie i zapaść CSRNet) albo **prześwietloną glebę** (Terraref: fałszywe zliczenia CSRNet).
Miękkie zdjęcia były też w treningu (7 domen europejskich), więc to nie jest „nieznane rozmycie”, tylko rozmycie w połączeniu
z innym wyglądem kłosów i tła. **Hipoteza do Dyskusji:** CSRNet przewiduje gęstość z drobnej tekstury kłosa (kłoski, ości); na
miękkim zdjęciu tej tekstury brakuje (zapaść), a ziarnista, jasna gleba ją udaje (fałszywe zliczenia). YOLO uczy się kształtu całego
obiektu z ramek na pełnym zdjęciu, więc mniej zależy od drobnej tekstury. Test bez zbioru testowego: sztuczne rozmycie zdjęć
walidacyjnych i porównanie spadku dokładności obu metod.

---

## 11. Rozmiar kłosów (notebook 09)

**Rysunki:** `rozmiar_klosow_domeny.png` (train vs test, zakres augmentacji skali), `rozmiar_vs_blad.png`.
**Tabela:** `rozmiar_klosow_domeny.csv`.

**Wniosek:** mediana kłosa w teście 48 px vs 70 px w treningu; 37% kłosów testowych jest mniejszych niż dolna granica
augmentacji skali (w treningu 6%). Mimo to **rozmiar nie tłumaczy błędu** (|ρ| ≤ 0,28): UQ i Terraref mają podobnie
małe kłosy, a UQ jest łatwe, Terraref najtrudniejsze; KSU ma kłosy średniej wielkości.

---

## 12. Bootstrap w parach (notebooki 10 i 16)

**Po co:** czy różnice są pewne, czy wynikają z tego, które zdjęcia/pola trafiły do testu. Różnica MAE na tych samych
zdjęciach (|błąd| uśredniony po ziarnach), 10 000 losowań, po zdjęciach i **po domenach** (losowanie całych 18 pól).

**Tabele:** `komplet_bootstrap.csv` (wersja z ziarnami), `bootstrap_pary_test.csv` (wcześniejsza, seed 42).

| różnica MAE (A − B) | wartość | 95% CI po domenach | istotna? |
|---|---|---|---|
| CSRNet 120 ep. (3) − YOLO26m default (3) | **+7,96** | [+3,06; +13,25] | tak, w każdej grupie |
| CSRNet crop_only (3) − YOLO26m default (3) | +5,50 | [+3,00; +8,13] | tak (≤ 34: nie) |
| CSRNet 120 ep. (3) − crop_only (3) | +2,47 | [−2,59; +7,17] | nie |
| CSRNet 120 ep. (3) − 60 ep. (3) | +0,08 | [−1,16; +1,26] | nie |
| YOLO26m default (3) − geom (3) | +0,12 | [−1,48; +1,69] | nie |

**Wniosek:** przewaga YOLO nad CSRNet jest istotna także przy losowaniu całych pól i na średnich z ziaren. Różnice między
wariantami tej samej metody znikają po domenach (zależą od tego, które pola są w teście). Uzasadnienie metody:
Bouthillier i in. 2021 (dobór danych to największe źródło zmienności wyniku).

---

## 13. GAME i ujemna masa (notebook 11; seed 42)

**Tabele:** `game_{validation,test}.csv`, `ujemna_masa_{validation,test}.csv`.

| test | CSRNet 120 epok | YOLO default | stosunek |
|---|---|---|---|
| GAME(0) = MAE | 18,55 | 9,71 | 1,91 |
| GAME(1), 2×2 | 20,51 | 11,40 | 1,80 |
| GAME(2), 4×4 | 23,07 | 13,63 | 1,69 |
| GAME(3), 8×8 | 28,22 | 16,73 | 1,69 |

**Wniosek:** YOLO jest lepsze na każdym poziomie siatki (1,7–1,9 ×). Na walidacji przewaga YOLO rosła z drobniejszą siatką
(1,09 → 1,70), czyli dobra suma CSRNet częściowo wynikała ze znoszenia się błędów. Ujemna masa jest pomijalna (0,5% masy).

---

## 14. Galeria najpoważniejszych pomyłek (notebook 12; seed 42)

**Rysunki:** `galeria_najgorsze_csrnet.png`, `galeria_najgorsze_yolo.png`, `galeria_dobre.png`, `galeria_terraref.png`
(wiersz: ramki z adnotacji | detekcje YOLO | mapa CSRNet). **Tabela:** `galeria_wybor.csv` (kolumna `obserwacja`).

**Wniosek:** Terraref: najgorsze zdjęcia są prześwietlone (jasność 158–206 vs mediana 120), a CSRNet pokrywa plamkami
**fakturę gleby**; YOLO też, ale kilkanaście ramek zamiast setek. KSU: zielone, słabo kontrastowe kłosy, mapa CSRNet pusta
(95 kłosów → 0), YOLO znajduje 84. Najgęstsze łany UQ: obie metody zaniżają o 30–55 (nachodzące kłosy).

---

## 15. Trzy hipotezy zaniżania i kalibracja (notebook 13; nachylenia dla ziaren z notebooka 16)

**Rysunek:** `hipoteza_h3_nachylenie.png`. **Tabele:** `hipotezy_zanizania.csv`, `kalibracja_csrnet.csv`.

| hipoteza | wynik | wspierana? |
|---|---|---|
| H1: małe kłosy | ρ rozmiar ~ bias domeny = −0,28 / +0,09 / +0,01 | nie |
| H2: zasłanianie (YOLO) | gubi 41–43% zasłoniętych vs 31–32% pozostałych, ale zasłoniętych tylko 2–3% | częściowo, mały wkład |
| H3: ciągnięcie do średniej | nachylenie < 1 na każdym ziarnie: YOLO 0,77–0,88, CSRNet 120 ep. 0,59–0,65, crop_only 0,54–0,55 | tak, mocno |

Kalibracja liniowa CSRNet (mnożnik z walidacji): 120 epok ×1,036 → 18,55 → 18,23; crop_only ×1,082 → 14,96 → 13,38.

**Wniosek:** zaniżanie to głównie „ciągnięcie do średniej”. Prosta kalibracja CSRNet poprawia gęste zdjęcia kosztem
rzadkich i nie znosi przewagi YOLO.

---

## 16. Augmentacja (notebooki 14 i 15)

**Rysunek:** `augmentacja_domeny.png`: zmiana MAE w domenach testowych po dodaniu augmentacji; lewy panel CSRNet
(geom_scale + cos − crop_only), prawy YOLO26m (geom − default); średnia z 3 par ziaren, wąsy min–max; osie X różne.
**Tabele:** `augmentacja_{walidacja,test,domeny_test}.csv`, `aug_vs_cos_{validation,test,efekty}.csv`.

| walidacja CSRNet, jedna zmiana względem crop_only | MAE | MAE > 54 |
|---|---|---|
| crop_only (3 ziarna) | 3,85 | 31,1 |
| thesis_aug / **geom_scale** / cosine / crop384 / box_kernel | 3,91 / **3,13** / 4,19 / 3,94 / 4,26 | 32,0 / **12,3** / 34,0 / 30,3 / 29,2 |

Układ 2 × 2 na teście (seed 42, analiza po fakcie): crop_only 14,96, cosine 16,49, geom_scale 17,13, geom_scale + cos 18,19;
efekt augmentacji +1,94 (CI po domenach [−2,67; 6,09]), cosinusa +1,30 ([0,18; 2,60]), interakcja ≈ 0.

**Wniosek:** w CSRNet augmentacja skali pomaga na walidacji prawie tylko na gęstych zdjęciach, a na teście pomaga w gęstych
polach UQ (−9 do −16) i szkodzi w KSU i Terraref (+5 do +15), we wszystkich parach ziaren; cosinus dokłada ok. +1,3. W YOLO
wariant geom ma **odwrotny** wzór w domenach (UQ +5 do +6,5, KSU −3 do −6, 3/3 ziaren), a łącznie default i geom są równe.
Związek z rozmiarem kłosów nie potwierdzony.

---

## 17. Generacje YOLO (notebook 16)

**Tabela:** `komplet_generacje_yolo.csv`.

| test | parametry (COCO) | MAE default / geom | MAE > 54 | mAP50-95 test | MAE wal. |
|---|---|---|---|---|---|
| YOLOv8m (2023) | 25,9 M | 11,52 / 11,35 | 15,7 / 16,0 | 0,350 / 0,336 | 2,70 / 2,79 |
| YOLO11m (2024) | 20,1 M | 12,87 / 11,84 | 17,6 / 16,5 | 0,304 / 0,348 | 3,06 / 3,02 |
| YOLO26m (2026), 3 ziarna | 21,9 M | 9,77 / 9,65 | 12,6 / 12,9 | 0,354 / 0,365 | 2,66 / 2,69 |

Bootstrap po domenach: YOLOv8m − YOLO26m +1,7 ([+0,6; +2,9]), YOLO11m − YOLO26m +2,2 do +3,1 (istotne), głównie w grupach > 34.

**Wniosek:** najnowszy YOLO26m liczy najlepiej, szczególnie gęste łany; na walidacji v8m i 26m były równe (znowu walidacja
nie rozróżnia). Ale **każda generacja YOLO (11,3–12,9) jest dokładniejsza od CSRNet (17,7)**, więc przewaga detekcji nie
wynika z samej nowej architektury. Ograniczenie: v8m i 11m po 1 ziarnie.

---

## 18. Kara za liczbę w stracie CSRNet (sugestia promotora; notebook 16)

**Tabela:** `komplet_kara_za_liczbe.csv`. Strata = MSE map + λ · |suma mapy / 100 − liczba kłosów| na wycinek.

| λ | najlepsze val MAE | średnia 5 ostatnich | bias wal. | MAE test |
|---|---|---|---|---|
| 0 (3 ziarna) | 2,942 ± 0,012 | 3,161 ± 0,043 | −0,68 | 17,73 ± 0,77 |
| 0,01 | 2,991 | 3,401 | −1,18 | 18,99 |
| 0,1 | 2,877 | 3,487 | −1,26 | 17,92 |
| 1 | 2,964 | 3,456 | −1,28 | 16,74 (bias −12,7) |

**Wniosek:** żadna λ nie spełnia reguły (oba kryteria lepsze o > 0,1). Kara nie zmniejszyła zaniżania (bias gorszy), a końcówka
treningu jest mniej stabilna. Na teście λ = 0,01 jest gorsza (+1,26, istotne po domenach), λ = 0,1 bez różnicy, a λ = 1 lepsza o 0,99
(CI po zdjęciach [−1,46; −0,55], po domenach [−2,87; +0,61], nieistotne): zysk tylko na zdjęciach ≤ 34 (−3,8; mniej fałszywych zliczeń
w Terraref: 8 zdjęć zamiast 13–17), kosztem większego zaniżania (bias −12,7 vs −9,9; > 54 bez poprawy). Silna kara „ścisza” całą mapę,
zamiast poprawiać liczbę w gęstych łanach. Reguła na walidacji niespełniona, więc główny CSRNet bez zmian; wybór λ = 1 na podstawie
testu byłby wyborem pod test (1 ziarno, różnica ok. 1,3 sd rozrzutu ziaren).

---

## 19. Odporność wniosków na ziarna (notebook 16)

**Tabela:** `komplet_odpornosc_ziarna.csv` (test, każde ziarno osobno).

| | CSRNet 120 ep. (s42 / s43 / s44) | YOLO26m default (s42 / s43 / s44) |
|---|---|---|
| MAE | 18,55 / 17,01 / 17,63 | 9,71 / 8,46 / 11,13 |
| zapaść (> 40 → < 15) | 117 / 80 / 97 | 2 / 0 / 9 |
| fałszywe zliczenia (≤ 15 → > 50) | 17 / 15 / 13 | 1 / 3 / 4 |
| nachylenie predykcja vs prawda | 0,59 / 0,65 / 0,62 | 0,82 / 0,77 / 0,88 |
| szerokość granic Blanda–Altmana | 107 / 103 / 104 | 38 / 42 / 53 |
| MAE KSU / UQ / Terraref | 35–39 / 8–11 / 20–22 | 9–20 / 8–12 / 9–11 |

**Wniosek:** wszystkie wnioski z analiz na seedzie 42 (zapaść KSU, fałszywe zliczenia Terraref, zaniżanie, szerokość
granic zgodności, trudne domeny) powtarzają się na pozostałych ziarnach. Uwaga: **na teście rozrzut między ziarnami jest dużo
większy niż na walidacji** (YOLO: sd 1,33 vs 0,11), głównie przez KSU; wynik pojedynczego treningu na nowych polach jest niepewny.

---

## 20. Znane vs nowe pola: known80 (notebook 16)

**Rysunek:** `komplet_known80_2x2.png` (rMAE obu metod na znanych i nowych polach). **Tabela:** `komplet_known80_2x2.csv`.

| rMAE (MAE) | znane pola (731 zdjęć z domen uczących) | nowe pola (oficjalny test, 1382) | wzrost |
|---|---|---|---|
| CSRNet 120 epok | **7,3%** (3,28) | 37,6% (18,33) | 5,1 × |
| YOLO26m default | 9,6% (4,30) | **24,2%** (11,81) | 2,5 × |

**Wniosek:** na znanych polach CSRNet jest dokładniejszy od YOLO z progiem z oficjalnej walidacji, ale z progiem dobranym na znanych
polach (A7, sekcja 25a) metody są równe (7,3% vs 7,2%); na nowych YOLO jest wyraźnie lepszy: **CSRNet traci przy przejściu na nowe
pola wyraźnie więcej niż YOLO**. To wyjaśnia, dlaczego w literaturze na losowym podziale wygrywa CSRNet. Zastrzeżenia: 1 ziarno;
YOLO na znanych polach zawyża (bias +3,15), bo próg pewności dobrano na oficjalnej walidacji (innych polach); sąsiednie wycinki
jednego zdjęcia mogą trafić do treningu i testu znanych pól.

---

## 21. Koszt obliczeniowy (`measure_cost.py`, T4)

| | CSRNet | YOLO26m |
|---|---|---|
| parametry | 16,3 M | 20,4 M (po złączeniu warstw) |
| GFLOPs na zdjęcie 1024×1024 | 866 | 175 |
| liczenie jednego zdjęcia (cały potok) | 171 ms (5,9 zdjęcia/s) | 62 ms (16,1 zdjęcia/s) |
| trening na T4 | 6,3–7,0 h (60 epok); 13,2 h (120) | 4,8–6,4 h (39–64 epoki) |
| trening na A100 | 3,3–4,2 h (120 epok) | 0,5–1,2 h |

**Wniosek:** lepszy wynik YOLO nie kosztuje więcej obliczeń: ok. 5 × mniej operacji i 2,7 × szybsze liczenie.
Tabele: `koszt_trening.csv`, `koszt_pomiar.csv`.

---

## 22. Skala: GWHD a zbiory tłumów (do Dyskusji)

| zbiór | obrazy | średnio obiektów | maks. | źródło |
|---|---|---|---|---|
| GWHD 2021 trening / test | 3657 / 1382 | 44,8 / 48,8 | 129 / 190 | adnotacje (policzone) |
| ShanghaiTech Part A | 482 | 501,4 | 3139 | MCNN [2], Tabela 1 (**do sprawdzenia**) |
| ShanghaiTech Part B | 716 | 123,6 | 578 | MCNN [2], Tabela 1 (**do sprawdzenia**) |

**Wniosek:** najgęstsze zdjęcie GWHD ma mniej obiektów niż średnie zdjęcie ShanghaiTech A, a kłosy mają po kilkadziesiąt
pikseli (mediana 48–70 px), więc detektor może je rozdzielić. To jedno z wyjaśnień, dlaczego mapy gęstości nie dały tu przewagi.

---

## 23. Porównanie z literaturą: CSNet (Li i in. 2024)

CSNet: CSRNet MAE 5,88, YOLOv8 8,96 na **losowym** podziale 80/10/10 (5206/651/652) i zdjęciach 512×512 (test z pól obecnych
w treningu). U mnie: oficjalny podział (nowe pola). Eksperyment known80 (sekcja 20) pokazuje na moich danych, że na znanych
polach CSRNet dorównuje YOLO (lub go wyprzedza przy progu YOLO z innych pól), więc wyniki nie są sprzeczne: odpowiadają na różne pytania.

---

## 24. Odpowiedź w trzech zdaniach (kiedy, gdzie, dlaczego modele się mylą)

1. **Kiedy:** wszystkie modele zaniżają tym bardziej, im gęstszy łan (nachylenie predykcja vs prawda 0,55–0,88), ale błąd
   względny YOLO jest prawie stały (15–23%), a CSRNet bez augmentacji skali ma sufit ok. 120 kłosów.
2. **Gdzie:** błędy zależą bardziej od pola niż od gęstości: CSRNet zawodzi na miękkich, mało ostrych zdjęciach, szczególnie
   z prześwietloną glebą (Terraref: liczy glebę) i z zielonymi kłosami (KSU: zapaść), a w 11 z 18 pól jest tak dobry jak YOLO.
3. **Dlaczego:** CSRNet gorzej przenosi się na nowe pola (na znanych polach jest równie dobry jak YOLO, na nowych dużo gorszy),
   a walidacja z innych pól nie pozwala tego wykryć ani poprawić.

---

## 25a. Analizy uzupełniające z 5.12 (notebook 18; post hoc, bez treningu)

Wszystkie po obejrzeniu wyników testu: w pracy jako analizy uzupełniające, nie zmieniają modeli głównych.
**Tabele:** `uzup_*.csv`; **rysunki:** `uzup_nasycenie_wycinki.png` (A3), `uzup_rozmycie_walidacji.png` (A1, po Colabie).

**A2. Czy inne kryterium walidacyjne przewidziałoby kolejność na teście?** Dla 9 wariantów CSRNet i 6 detektorów
(średnie z ziaren) korelacja rang kryterium walidacyjnego z MAE testowym:

| kryterium na walidacji | CSRNet | YOLO |
|---|---|---|
| MAE (zwykłe) | −0,69 | **+0,89** |
| średnia MAE po domenach | −0,55 | +0,71 |
| średnia rMAE po domenach | −0,71 | +0,60 |
| średnia MAE po 3 grupach liczby kłosów | −0,52 | +0,20 |
| MAE najgorszej domeny | −0,52 | +0,09 |
| MAE ważone udziałem grup w teście | −0,52 | +0,09 |

Wniosek: **żadne z prostych kryteriów nie naprawia wyboru dla CSRNet** (wszystkie ujemne; każde wskazuje wariant z karą
za liczbę, na teście 16,7–17,9, a najlepszy na teście crop_only 15,3). Dla YOLO najlepiej działa zwykłe MAE. Problem nie leży
w ważeniu walidacji, tylko w tym, że walidacja nie zawiera pól podobnych do KSU i Terraref. (Przy 9 zamiast 7 wariantów
CSRNet korelacja zwykłego MAE wynosi −0,69 zamiast −0,82.)

**A3. Wyjaśnienie nasycenia.** Liczba kłosów w wycinku 256 × 256 px losowanym jak w treningu:
crop_only mediana 3, p99 = 8, maks. 17; geom_scale p99 = 13, maks. 33. W oknach 256 × 256 najgęstszych zdjęć walidacyjnych
(UQ_5) mediana 8, a 43% okien ma więcej kłosów niż 99% wycinków treningowych crop_only (w teście > 100 kłosów: 34%).
Wniosek: **model bez augmentacji skali prawie nie widział w treningu tak gęstych wycinków**, co potwierdza wyjaśnienie
nasycenia; augmentacja skali wydłuża ogon rozkładu (6,5% wycinków powyżej 8 kłosów zamiast 1%).

**A4. Fałszywe zliczenia w Terraref: plamki, nie tło.** Na 17 zdjęciach Terraref z ≤ 15 kłosami i predykcją > 50
(seed 42): mediana prawdy 4, sumy mapy 130, z czego 108 pochodzi z komórek ≥ 0,01 (wyraźne plamki); udział tła
(< 0,01) 17%, podobny jak na innych zdjęciach (16–29%). Próg na mapie dobrany na walidacji = 0 (każdy próg > 0 od razu
pogarsza walidację: 2,91 → 3,45 przy 0,002), więc progowanie nie pomaga. Wniosek: **CSRNet tworzy na jasnej glebie
plamki podobne do kłosów**, a nie rozmyte tło; hipoteza „brak progu” odrzucona. Na ziarnach 43 i 44 to samo (próg z walidacji = 0).

**A5. Zdjęcia z ≥ 100 kłosami** (81 zdjęć, 3 ziarna): CSRNet 21,1 / 15,7 / 18,7, YOLO 20,7 / 21,1 / 12,3; różnica
+0,45, 95% CI po zdjęciach [−1,70; +2,84], po domenach [−3,77; +6,29]. Obie metody zaniżają (bias −17,9 i −15,7).
Wniosek: **w najgęstszych łanach metody są porównywalne**.

**A7. known80 z progiem YOLO dobranym na znanych polach** (walidacja krzyżowa na połówkach testu znanych pól):
YOLO rMAE 9,6% → **7,2%** (bias +3,15 → +0,18), CSRNet 7,3%. Wniosek: **przewaga CSRNet na znanych polach wynikała
z progu YOLO dobranego na innych polach; przy progu z tych samych pól metody są równe.** Na nowych polach CSRNet nadal
traci dużo więcej (37,6% vs 24,2%; wzrost względem znanych pól 5,1 × vs 3,4 ×).

**A1. Test rozmycia walidacji** (oba modele główne, 3 ziarna; rysunek `uzup_rozmycie_walidacji.png`):

| σ rozmycia [px] | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| ostrość walidacji (mediana) | 725 | 370 | 96 | 29 | 12 |
| MAE CSRNet (× bez rozmycia) | 2,94 | 3,74 (×1,27) | 8,53 (×2,9) | 14,51 (×4,9) | 21,08 (×7,2) |
| MAE YOLO26m (× bez rozmycia) | 2,67 | 3,36 (×1,26) | 5,74 (×2,2) | 8,91 (×3,4) | 13,51 (×5,1) |
| bias CSRNet / YOLO | −0,7 / −0,2 | −2,7 / −1,6 | −8,4 / −4,0 | −14,5 / −4,1 | −21,0 / −4,2 |

Wniosek: przy silniejszym rozmyciu (σ ≥ 2) CSRNet traci wyraźnie więcej i **błąd CSRNet to prawie wyłącznie zaniżanie**
(bias ≈ −MAE: mapa gaśnie, jak zapaść w KSU), a YOLO myli się w obie strony (bias ok. −4). To wspiera hipotezę, że CSRNet
opiera się na drobnej teksturze. Zastrzeżenie: przy σ = 1, czyli ostrości zbliżonej do pól KSU i Terraref (164–630), obie metody
tracą tyle samo (×1,27), więc samo rozmycie tej siły nie tłumaczy całej różnicy na teście; liczy się połączenie z innym wyglądem pól.

**A6. YOLO26m bez NMS** (głowica one-to-one, próg z walidacji, 3 ziarna): walidacja 2,76 vs 2,67 z NMS, test 10,84 vs 9,77,
≥ 100 kłosów 20,9 vs 18,0. Wniosek: **tryb bez NMS nie jest lepszy**; NMS nie jest przyczyną zaniżania w gęstych łanach (H2 nie wsparta).

---

## 25b. Eksperymenty uzupełniające B1–B4 z treningiem (6.12; PLGrid; post hoc)

Każdy różni się od głównego CSRNet (120 epok) jedną zmianą; reguła zapisana przed startem (dziennik 6.12): wariant lepszy, jeśli na
walidacji najlepsze MAE i średnia 5 ostatnich ocen są niższe od odniesienia (2,942 ± 0,012 i 3,161 ± 0,043) o ponad 0,1. Test raz,
po treningach, jako obserwacja post hoc; **modele główne się nie zmieniają**. Tabele: `komplet_wyniki.csv`, `komplet_bootstrap.csv` (przedziały bootstrap w 25b i 25c przepisane z tego pliku 8.12).

| eksperyment | ziarna | val: najlepsze / 5 ostatnich | reguła | MAE test | test − CSRNet 120 ep. [CI po domenach] | KSU / Terraref / UQ (test) |
|---|---|---|---|---|---|---|
| CSRNet 120 epok (odniesienie) | 3 | 2,94 / 3,16 | – | 17,73 ± 0,77 | – | 37,0 / 20,7 / 9,6 |
| **B1** s = 1000 | 1 | 3,14 / 3,48 | gorzej | 19,72 | +1,99 [+0,94; +3,08] | 40,6 / 24,3 / 10,9 |
| **B2** wycinek 512 | 3 | **2,66 / 2,89** | **spełniona** | **15,36 ± 0,41** | −2,37 [−3,65; −1,17] | 32,8 / 15,6 / 8,6 |
| **B3** augm. odpornościowa | 3 | 3,34 / 3,58 | gorzej | **13,01 ± 0,18** | **−4,72 [−7,89; −1,50]** | 25,6 / **9,7** / 10,2 |
| **B4** DM-Count (v1) | 1 | 30,05 / 30,33 | – | 48,80 | trening się zapadł (mapa ≈ 0) | – |
| YOLO26m default | 3 | 2,67 | – | 9,77 ± 1,33 | – | 14,0 / 10,1 / 10,5 |

- **B1 (s = 1000):** gorzej na walidacji i na teście. Mnożnik 100 był dobrym wyborem dla tego zbioru.
- **B2 (wycinek 512):** jedyny wariant spełniający regułę na walidacji (−0,30 i −0,32) i lepszy na teście o 2,9 kłosa we wszystkich
  grupach (1 ziarno). Wcześniejsze przypuszczenie, że większy wycinek nic nie da (384 nie pomógł), się nie potwierdziło.
  Zgodnie z regułą przy ciekawym wyniku: dodatkowe ziarna (43, 44) z osobną regułą.
  **Ziarna 43/44 (6.12): reguła spełniona na 3 ziarnach.** Najlepsze MAE walidacji 2,657 ± 0,045 (ziarna 2,644 / 2,707 / 2,620)
  wobec 2,942 ± 0,012 (−0,29); średnia 5 ostatnich ewaluacji 2,887 ± 0,100 (2,844 / 3,002 / 2,816) wobec 3,160 ± 0,043 (−0,27).
  Oba kryteria niższe o więcej niż 0,1 dla każdego ziarna z osobna. Test 3 ziaren: 15,36 ± 0,41 (sekcja 25c).
- **B3 (augmentacja odpornościowa):** zgodnie z przewidywaniem na (ostrej) walidacji gorzej, ale **na teście najlepszy CSRNet ze
  wszystkich** (13,0 ± 0,2; rozrzut ziaren mały): fałszywe zliczenia w Terraref znikają (15 → 0,3 zdjęcia; MAE Terraref 20,7 → 9,7,
  tyle co YOLO), zapaść w KSU maleje (98 → 16 zdjęć; MAE KSU 37,0 → 25,6), nachylenie predykcja vs prawda 0,62 → 0,80 (jak YOLO).
  To bezpośrednio potwierdza przyczyny błędów z sekcji 10a (prześwietlona gleba, miękkie zdjęcia). YOLO nadal lepsze (+3,24 kłosa,
  CI po domenach [+0,75; +6,18]), z wyjątkiem zdjęć ≤ 34 (różnica −0,3, nieistotna). Walidacja tego nie pokazała, bo nie ma takich zdjęć: kolejny
  przykład, że wybór na walidacji przy przesunięciu domen jest zawodny.
- **B4 (DM-Count):** pierwsza wersja nie zadziałała: od 1. epoki mapa ≈ 0 (MAE wal. 30, bias −30). Przyczyna (sprawdzona na gradientach):
  przy koszcie OT w pikselach gradient OT jest ok. 700 × większy od gradientu straty liczby i zbija mapę do zera. Poprawka: współrzędne
  znormalizowane (opcja norm-cood oficjalnego kodu; ten sam plan transportu, gradient OT 0,67 vs 16) — trening v2 do uruchomienia.
  Wynik v1 to błąd adaptacji, nie ocena metody DM-Count. **Wersja v2 też się zapadła** (krótka próba: predykcje −0,05 ± 0,003 wobec
  23,9 ± 8,0 dla zwykłego CSRNet) i została przerwana; B4 = nieudana adaptacja DM-Count do CSRNet (dwie próby), dalsze próby odłożone.
  **Wersja v3 (8.12)** po diagnozie (`check_dm_count.py`: na starcie masa mapy 0,002 kłosa na wycinek, gradienty OT/TV ~ 1 / masa zbijały
  mapę do zera; gradient OT sam w sobie poprawny): softplus na wyjściu, bias z danych, min_mass 1, w_ot 1,0. Krótka próba: zapadania
  już nie ma (masa 2,81), ale predykcje stałe (44,93 ± 0,00), kryterium niespełnione → **B4 zamknięty: nieudana adaptacja (trzy próby)**.
  Przyczyna ogólna: DM-Count jest projektowany dla setek obiektów na wycinek, tu 1–3 kłosy na wycinek 256 px.

**Modele B na rozmytej walidacji** (`slurm/blur.sh`, A100; rysunek `uzup_rozmycie_walidacji.png`, tabela `uzup_rozmycie.csv`):

| MAE walidacji (× bez rozmycia) | σ = 0 | σ = 1 | σ = 2 | σ = 3 | σ = 4 | bias przy σ = 4 |
|---|---|---|---|---|---|---|
| CSRNet 120 epok (3 ziarna) | 2,94 | 3,74 (×1,27) | 8,53 (×2,9) | 14,51 (×4,9) | 21,08 (×7,2) | −21,1 |
| B1 s = 1000 | 3,14 | 4,17 (×1,33) | 9,56 (×3,1) | 16,25 (×5,2) | 23,25 (×7,4) | −23,2 |
| B2 wycinek 512 | 2,64 | 3,47 (×1,31) | 8,78 (×3,3) | 14,36 (×5,4) | 20,41 (×7,7) | −20,4 |
| **B3 augm. odpornościowa (3 ziarna)** | 3,34 | 3,82 (×1,14) | **5,20 (×1,6)** | **6,17 (×1,8)** | **8,51 (×2,6)** | −5,9 |
| YOLO26m default (3 ziarna) | 2,67 | 3,36 (×1,26) | 5,74 (×2,2) | 8,91 (×3,4) | 13,51 (×5,1) | −4,2 |

- **B3 przestaje „gasnąć” przy rozmyciu:** bias bliski zera aż do σ = 3 (CSRNet bez tej augmentacji: −14,5), a przy σ ≥ 2 ma mniejszy błąd
  niż YOLO. Mechanizm zapaści na miękkich zdjęciach daje się więc usunąć treningiem. Zastrzeżenie: B3 widział w treningu rozmycie
  σ ≤ 2,5 px, więc ten test jest dla niego częściowo „znanym” zaburzeniem; mocniejszym dowodem jest wynik na prawdziwych polach testowych
  (Terraref, KSU, wyżej).
- **B2 (wycinek 512) i B1 tracą przy rozmyciu tak samo jak główny CSRNet** (×7,4–7,7). Poprawa B2 na teście (−2,9) nie wynika więc
  z odporności na rozmycie, tylko z czegoś innego (prawdopodobnie większy kontekst i gęstsze wycinki w treningu, por. A3).

---

## 25. Status eksperymentów (30.11)

Wszystkie zaplanowane treningi zakończone, ocenione na walidacji i raz na teście (`slurm/test.sh`, zadanie 3595761);
komplet plików pobrany, notebooki 01, 02 i 16 przeliczone z λ = 1.

---

## 26. Do sprawdzenia / przetestowania (otwarte)

Eksperymenty (opcjonalne, po referacie albo jako „dalsze prace”):
- [ ] **Szersza augmentacja skali CSRNet** (od ×0,4): 37% kłosów testowych jest poniżej obecnego zakresu. Uczciwie: augmentacja
      skali szkodzi w KSU/Terraref niezależnie od rozmiaru kłosów, więc raczej nie naprawi głównych błędów. Jedna zmiana, reguła na walidacji.
- [ ] **YOLO bez NMS** (`nms=False`, głowica one-to-one YOLO26) na tych samych wagach, najpierw walidacja (H2).
- [ ] Ziarna 43/44 dla YOLOv8m i YOLO11m (porównanie generacji na 1 ziarnie; rozrzut YOLO26m na teście sd 1,3).
- [x] Próg YOLO dobrany na znanych polach w known80: zrobione 5.12 (A7, sekcja 25a).
- [ ] Walidacja leave-domain-out – kierunek dalszych prac (nowe treningi, inny zbiór uczący).
- [ ] **Test wrażliwości na rozmycie** (bez treningu i bez zbioru testowego): rozmyć zdjęcia walidacyjne filtrem Gaussa o kilku
      siłach i porównać spadek MAE CSRNet i YOLO; sprawdza hipotezę z sekcji 10a.
- [ ] Faster R-CNN – tylko przy dużym zapasie czasu.

Sprawdzenia formalne i źródła:
- [ ] Liczby ShanghaiTech w Tabeli 1 MCNN [2] (strona artykułu była niedostępna dla czatu).
- [ ] Czy w Colabie było zainstalowane albumentations (linia „albumentations:” w logu treningu YOLO).
- [ ] Gulrajani i Lopez-Paz, „In Search of Lost Domain Generalization”, ICLR 2021 – sprawdzić przed cytowaniem.
- [ ] Bouthillier i in. 2021 – przeczytać samodzielnie (streszczenie, sekcja 2.2, zakończenie); dane wydania MLSys.
- [ ] Formuła podziękowania dla PLGrid (`docs/plgrid.md`) – potwierdzić w Portalu PLGrid; grant PLG/2026/020402.
- [ ] Szczegóły treningu CSRNet w CSNet (epoki, augmentacje), jeśli mają trafić do tekstu.
- [ ] Kolumna `obserwacja` w `galeria_wybor.csv`.
- [ ] Utokyo_3: możliwe niepełne adnotacje (31 → 64 na jednym zdjęciu) – wspomnieć lub sprawdzić.

---

## 27. Do zapisania w pracy (zebrane uwagi)

**Dane i Metoda:**
- Dlaczego oficjalny podział z nowymi polami (praktyka); losowy podział CSNet to inne pytanie, nie błąd.
- Liczba zdjęć testowych **1382** (nie 1381); para identycznych zdjęć w Terraref_2 zostawiona.
- Baseline liczony tylko z adnotacji uczących.
- Ustawienia liczenia YOLO (sekcja 3); IoU 0,5 przy liczeniu vs 0,7 przy mAP; próg osobno dla każdego treningu.
- Augmentacje: porównanie praktyczne (default) i wyrównane (geom); różnice, których nie da się wyrównać – `docs/yolo_wybor.md`.
- Sprzęt: T4 (Colab) i A100 (PLGrid, Athena), te same biblioteki; commit i numer zadania przy każdym treningu.
- Przy patience 15 długość treningu YOLO zależy od ziarna i sprzętu (20–65 epok).
- Reguły decyzji zapisywane przed treningiem; test oceniany raz na model, po decyzji; wyjątek: układ 2 × 2 (analiza po fakcie).
- Wynik wariantu = średnia ± sd z 3 ziaren; bootstrap po zdjęciach i po domenach.
- Podziękowanie dla PLGrid (ACK Cyfronet AGH, grant PLG/2026/020402).

**Wyniki:**
- Wnioski A.1–A.7, zdanie o baseline'ie (sekcja 2), trzy zdania z sekcji 24.
- 120 epok: lepsze na walidacji, bez zmiany na teście; decyzja zgodnie z regułą się nie zmienia.
- Kalibracja, wyrównana augmentacja YOLO i generacje YOLO jako „porównanie wyrównane” i analizy dodatkowe.

**Dyskusja i ograniczenia:**
- Walidacja nie przewiduje kolejności wariantów na teście (CSRNet: korelacja rang −0,82); przesunięcie domen.
- known80: na znanych polach metody równe (przy progu YOLO z tych samych pól), na nowych CSRNet dużo gorszy (1 ziarno, sekcje 20 i 25a).
- Przewaga YOLO skupiona w 7 domenach o miękkich zdjęciach (zielone kłosy, prześwietlona gleba); podział wybrany po obejrzeniu
  wyników (obserwacja, nie test); hipoteza „CSRNet zależy od drobnej tekstury” do sprawdzenia testem rozmycia.
- Duży rozrzut między ziarnami na teście (zwłaszcza YOLO w KSU) – pojedynczy trening nie wystarcza do wniosków.
- Nachylenie < 1 może częściowo wynikać z błędu adnotacji (błąd w zmiennej objaśniającej rozmywa nachylenie).
- Możliwe przyczyny ciągnięcia do średniej: strata MSE, rozkład treningu (średnio 45 kłosów), małe wycinki 256 px.
- H2 dla CSRNet niesprawdzalna tą metodą; „pominięte” w H2 obejmuje też ramki przesunięte.
- GAME: plamka σ = 10 px może przechodzić przez granice kratek; Bland–Altman zakłada rozkład bliski normalnemu.
- Bootstrap mierzy niepewność doboru pól; zmienność treningu – przez 3 ziarna (generacje, kara, known80: po 1 ziarnie).
- Kalibracja: walidacja ma tylko 54 zdjęcia > 54 kłosów.
- Jedno σ (10 px), jądro Gaussa bez analizy wrażliwości; brak losowania hiperparametrów; jeden stały test.
- Odpowiedź na hipotezę z zakresem ważności („dla tych implementacji, tego zbioru i nowych pól”).

---

## 25c. B2 (3 ziarna), B6, B7, B8, B10 (7.12; PLGrid; post hoc)

Reguły zapisane przed startem (dziennik 6.12). Test raz na model. Tabele: `uzup_known80_3ziarna.csv`, `uzup_known80g_3ziarna.csv`,
`uzup_eksperymenty_B_test.csv`; rysunki `uzup_eksperymenty_B_test.png`, `uzup_znane_nowe_pola.png`.

**B2 wycinek 512, 3 ziarna.** Walidacja: reguła spełniona (2,657 ± 0,045 / 2,887 ± 0,100 wobec 2,942 / 3,160). Test 14,88 / 15,64 / 15,56 →
**15,36 ± 0,41** (CSRNet 120 epok 17,73 ± 0,77): −2,37, CI po zdjęciach [−2,64; −2,11], po domenach [−3,65; −1,17]. Pierwsze ziarno było
najlepsze, średni zysk mniejszy niż z 1 ziarna (−2,4 zamiast −2,9). Poprawa w każdej rodzinie domen (KSU 37,0 → 32,8, Terraref 20,7 → 15,6,
UQ 9,6 → 8,6) i w każdej grupie liczności; zapaść 98 → 62 zdjęcia, fałszywe 15 → 11. Nadal gorszy od B3 (+2,35, CI po domenach [+0,16; +4,68])
i od YOLO (+5,59 [+1,55; +10,21]). Rozmycie: wszystkie 3 ziarna tracą jak główny CSRNet (σ = 4: 19,3–20,4, bias ≈ −MAE).

**B2 na polach testowych** (notebook 18, `uzup_b2_domeny.csv`, rysunek `uzup_b2_domeny.png`; różnica B2 − CSRNet sparowana, CI po zdjęciach
domeny): B2 istotnie lepszy w **14 z 18 domen**, istotnie gorszy w 1 (CIMMYT_3, +0,3), bez różnicy w 3. Największe zyski tam, gdzie CSRNet
robił katastrofalne błędy: Terraref_1 −7,1 (fałszywe zliczenia 11 → 6,7 zdjęcia), KSU_1 −5,1 (zapaść 41 → 23), KSU_2 −4,4, KSU_3 −4,0,
Terraref_2 −2,6, UQ_7 −2,5. Mimo to KSU zostaje 2–3 razy gorsze niż YOLO (np. KSU_1 41,5 vs 15,4), a B3 poprawia KSU i Terraref
znacznie mocniej. Większy wycinek łagodzi oba typy błędów, ale ich nie usuwa; usuwa je dopiero augmentacja celowana w jakość zdjęć (B3).
Na polach „regularnych” (CIMMYT_2–3, ARC_1, NAU_2–3, UQ_9–11) metody gęstości (CSRNet, B2) są równe YOLO albo lepsze.

**B6 generacje YOLO, 3 ziarna** (MAE test, średnia ± sd; walidacja w nawiasie):

| model | default | geom |
|---|---|---|
| YOLO26m | 9,77 ± 1,33 (2,66) | 9,65 ± 0,46 (2,69) |
| YOLOv8m | 10,09 ± 1,31 (2,61) | 10,97 ± 0,98 (2,80) |
| YOLO11m | 11,22 ± 1,93 (2,83) | 11,66 ± 1,08 (3,10) |

Różnice względem YOLO26m: v8m default +0,32, v8m geom +1,32, 11m default +1,45, 11m geom +2,01. **Żadna nie spełnia reguły** (> 2 sd
i CI po domenach bez zera): dla 11m CI po domenach wyklucza 0, ale różnica mieści się w 2 sd (rozrzut ziaren 1–2 kłosy). Wniosek: YOLO26m
jest nominalnie najlepszy, ale generacje są nierozróżnialne przy 3 ziarnach; wybór YOLO26m do porównania nie przesądza wyniku.
Różnica CSRNet − YOLO (≈ 8 kłosów) jest kilkukrotnie większa niż różnice między generacjami.

**B8 Faster R-CNN** (ResNet-50 FPN v2, 1 ziarno, próg 0,33 z walidacji): walidacja 2,92 (jak YOLO 2,66 i CSRNet 2,94), **test 11,36**,
bias −11,05 (prawie wyłącznie zaniżanie; nachylenie 0,75). Względem YOLO26m (3 ziarna) +1,59, CI po zdjęciach [+1,20; +1,99],
po domenach [−0,44; +4,09]; względem CSRNet −6,37 [po domenach −12,30; −0,18]. Rodziny: KSU 14,7, Terraref 7,5 (najlepszy ze wszystkich),
**UQ 20,0** (najgorszy), pozostałe 6,0; zapaść 1 zdjęcie, fałszywe 0. > 54 kłosów: 17,7 (YOLO 12,6, CSRNet 23,9). Wniosek: drugi,
niezależny detektor też jest wyraźnie lepszy od CSRNet na nowych polach i nie ma katastrofalnych błędów CSRNet, więc przewaga
podejścia detekcyjnego nie jest właściwością jednej architektury YOLO. Słabość Faster R-CNN to zaniżanie w gęstych łanach (UQ).

**B7 known80 (podział losowy), 3 ziarna** (rMAE %, średnia ± sd):

| | znane pola | nowe pola (oficjalny test) |
|---|---|---|
| CSRNet 120 epok | 8,31 ± 1,00 | 36,23 ± 1,15 |
| YOLO26m, próg z walidacji | 8,16 ± 1,29 | 22,92 ± 1,63 |
| YOLO26m, próg ze znanych pól (krzyżowo) | 7,19 ± 0,62 | – |

Reguła: różnica CSRNet − YOLO na znanych polach +1,12 pp (ziarna −0,14 / +0,67 / +2,84), w granicach 2 sd (1,99) → **wniosek utrzymany:
na znanych polach metody równe, na nowych CSRNet traci dużo więcej** (+13,3 pp, ziarna +12,1 do +14,5, ≫ 2 sd = 3,3). Wynik z ziarna 42
(CSRNet 7,3%) był korzystny dla CSRNet; średnio CSRNet 8,3%.

**B10 known80g (podział po grupach sąsiednich wycinków, bez przecieku), 3 ziarna:**

| | znane pola | nowe pola |
|---|---|---|
| CSRNet 120 epok | 7,69 ± 0,13 | 35,94 ± 1,09 |
| YOLO26m, próg z walidacji | 8,05 ± 0,54 | 23,39 ± 1,75 |
| YOLO26m, próg ze znanych pól | 7,18 ± 0,14 | – |

- Znane pola: CSRNet − YOLO (próg ze znanych pól) **+0,51 pp** (ziarna +0,53 / +0,63 / +0,37); rozrzut ziaren bardzo mały, więc formalnie
  poza 2 sd (0,29): YOLO minimalnie lepszy (≈ 0,2 kłosa przy średnio 44 kłosach). Z progiem YOLO z oficjalnej walidacji CSRNet lepszy (−0,36 pp).
  Różnica na znanych polach jest więc rzędu 0,5 pp i zależy od progu YOLO; na nowych polach **+12,6 pp** (≫ 2 sd = 3,5).
- **Wpływ przecieku znikomy:** known80g − known80: CSRNet −0,6 pp, YOLO (próg ze znanych) 0,0 pp, nowe pola bez zmian. Choć 77% zdjęć
  testu znanych pól miało sąsiada w treningu, nie zaniżało to błędu: sąsiedni wycinek to inny fragment łanu, a liczba kłosów zależy od
  lokalnej treści. **Korekta wcześniejszego wniosku (25b, B10): test znanych pól nie był „zbyt optymistyczny” w mierzalnym stopniu.**
- Wniosek końcowy z B7 + B10: **na polach znanych z treningu obie metody mają ok. 7–8% błędu, na nowych polach CSRNet ok. 36%, YOLO ok. 23%**.
  Przewaga detektora wynika z przenoszenia na nowe pola, nie z dokładności liczenia w znanych warunkach.

---

## 25d. Symulacja zdjęć z drona: pomniejszone zdjęcia testowe (9.12; analiza uzupełniająca, post hoc, bez treningu)

`drone_test.py` + `slurm/drone.sh` (Athena A100), notebook 18 (ostatnia sekcja). Zdjęcia testowe pomniejszone ×1–×4 (Lanczos;
1024 / 512 / 344 / 256 px), modele bez zmian (3 ziarna każdy), YOLO z progiem z walidacji przy 1024 px. Mediana rozmiaru kłosa
(√(szer. · wys.) ramki) na teście: 48 px przy 1024 px → 24 / 16 / 12 px. Kontrola ×1: CSRNet zgodny z oceną testową co do < 0,1 kłosa,
YOLO co do 1 detekcji (21 zdjęć jednego ziarna, pewność przy progu; inne GPU), MAE identyczne. Tabele `uzup_dron.csv`,
`uzup_dron_bootstrap.csv`, `uzup_dron_rodziny.csv`; rysunek `figures/uzup_dron.png`.

| MAE test (× względem ×1) | ×1 (kłos 48 px) | ×2 (24 px) | ×3 (16 px) | ×4 (12 px) |
|---|---|---|---|---|
| CSRNet 120 epok | 17,73 | 18,58 (×1,05) | 29,16 (×1,64) | 38,19 (×2,15) |
| B2 wycinek 512 | 15,36 | 17,25 (×1,12) | 28,52 (×1,86) | 37,76 (×2,46) |
| B3 augm. odpornościowa | 13,01 | 19,10 (×1,47) | 31,27 (×2,40) | 39,84 (×3,06) |
| YOLO26m default | 9,77 | 15,09 (×1,54) | 28,23 (×2,89) | 36,00 (×3,68) |
| CSRNet − YOLO [CI po domenach] | +7,96 [+3,04; +13,23] | +3,49 [+0,85; +6,23] | +0,93 [−0,90; +2,84] | +2,19 [+0,81; +3,68] |

- **Wszystkie modele zawodzą przy małych kłosach**: przy ×3–×4 rMAE 58–82%, błąd to prawie wyłącznie zaniżanie (bias ≈ −MAE).
  Modele były trenowane na kłosach ok. 29–67 px (augmentacja skali 0,6–1,4), więc ×2 i dalej to ekstrapolacja poza zakres treningu.
- **Mapa gęstości traci względnie wolniej** (CSRNet ×2,2 przy ×4, YOLO ×3,7), więc przewaga YOLO maleje z 8,0 do 0,9 kłosa przy ×3
  (nieistotna po domenach; B2 − YOLO przy ×3: +0,29, też nieistotna). **Ale CSRNet nigdzie nie jest lepszy od YOLO**: przy ×4 YOLO
  znów wyraźnie lepszy (+2,2, CI bez zera). Hipoteza „mapy gęstości odrabiają straty przy małych obiektach” wsparta tylko częściowo
  (mniejszy spadek), nie w sensie wygranej.
- **Ciekawy efekt przy ×2 dla CSRNet:** KSU 36,9 → 27,1 i Terraref 20,7 → 10,8 (zdjęcia ≤ 34 kłosów 14,0 → 8,1), za to UQ 9,6 → 32,3.
  Pomniejszenie „wyostrza” miękkie zdjęcia KSU/Terraref (mniejsza zapaść i mniej fałszywych zliczeń), a w gęstych łanach UQ drobne kłosy
  się zlewają. Spójne z hipotezą o jakości zdjęć (sekcje 10a, A1): CSRNet zależy od skali i ostrości tekstury, na której był uczony.
- B3 traci przy pomniejszeniu najszybciej spośród CSRNet: jego odporność dotyczy jakości zdjęcia, nie skali.
- Wniosek do „dalszych prac”: do zdjęć z drona żadna z metod nie przenosi się bez dodatkowego treningu; potrzebna augmentacja skali
  do ok. 0,25 albo dane z drona. Mniejszy względny spadek map gęstości uzasadnia sprawdzenie ich w tym scenariuszu po takim treningu.
