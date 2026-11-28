# Notatki z lektur

## Bouthillier i in. 2021: *Accounting for Variance in Machine Learning Benchmarks* [23]

X. Bouthillier, P. Delaunay, M. Bronzi, A. Trofimov, B. Nichyporuk, J. Szeto, N. Sepah, E. Raff, K. Madan,
V. Voleti, S. Ebrahimi Kahou, V. Michalski, D. Serdyuk, T. Arbel, C. Pal, G. Varoquaux, P. Vincent.
arXiv:2103.03098 (zgłoszone na MLSys 2021), https://arxiv.org/abs/2103.03098.
Uwaga do bibliografii: nagłówek wersji HTML podaje „Proceedings of the 3rd MLSys Conference”. Rok i dane
wydania sprawdź na stronie konferencji MLSys przed wpisaniem do bibliografii.

Notatkę zrobiłam ze strony arXiv i z części tekstu (sekcje 1–3). Wniosków z ostatnich sekcji nie czytałam
dosłownie, więc przed cytowaniem przeczytaj sama co najmniej streszczenie, sekcję 2.2 i zakończenie.

**O czym jest.** Wynik modelu uczenia maszynowego zależy od wielu losowych czynników. Porównanie „A lepsze
od B” na podstawie jednego treningu może być przypadkowe. Autorzy modelują cały proces porównywania
i mierzą, ile zmienności wnosi każdy czynnik. Badają pięć zadań: CIFAR10/VGG11, PascalVOC/FCN-ResNet18,
GLUE SST-2 i RTE z BERT oraz wiązanie peptydów MHC I z płytkim MLP.

**Źródła zmienności, które badają:**
- dobór danych, czyli który podział trening/test (losowanie bootstrapowe);
- augmentacja danych;
- inicjalizacja wag (seed);
- dropout;
- kolejność danych w treningu;
- wybór hiperparametrów (losowe przeszukiwanie, siatka, optymalizacja bayesowska).

**Najważniejsze ustalenia (sekcja 2.2):**
- **największym źródłem zmienności jest dobór danych** (bootstrap zbioru);
- inicjalizacja wag daje zwykle mniej niż połowę tej zmienności, mniej więcej tyle co kolejność danych;
- dobór hiperparametrów wnosi zmienność porównywalną z inicjalizacją wag.

**Zalecenia (sekcja 1):**
1. Losować jak najwięcej źródeł zmienności: seed, dobór danych, augmentację, a nawet przeszukiwanie
   hiperparametrów. Zmniejsza to błąd standardowy średniego wyniku.
2. Nie rozstrzygać „A lepsze od B” na podstawie samych średnich. Trzeba uwzględnić zmienność, np. wymagając
   odpowiednio dużego prawdopodobieństwa, że A wygra z B w pojedynczym przebiegu.
3. Zamiast jednego stałego zbioru testowego woleć metody z ponownym losowaniem (np. out-of-bootstrap),
   bo lepiej wykrywają małe poprawy.

**Co to znaczy dla mojej pracy:**
- Uzasadnia **3 seedy** dla CSRNet i YOLO oraz raportowanie średniej ± odchylenia zamiast pojedynczego wyniku
  (w planie i dzienniku: reguły „różnica większa niż rozrzut między seedami”).
- Uzasadnia **bootstrap przedziałów ufności** (notebook 10). Zgodnie z artykułem zmienność wynikająca z doboru
  danych jest największa, a u mnie, przy przesunięciu domen, najlepiej oddaje ją **bootstrap po domenach**.
  To on pokazał, że różnice między wariantami tej samej metody nie są pewne, a przewaga YOLO nad CSRNet tak.
- Ograniczenie, które trzeba uczciwie opisać: hiperparametrów nie losowałam, oficjalny test jest jeden
  i stały (podział GWC 2021), a niektóre modele mają na teście po jednym seedzie.
- Argument na obronę: „wnioski opieram na różnicach większych niż zmienność między treningami i między polami,
  a nie na pojedynczym wyniku”.
