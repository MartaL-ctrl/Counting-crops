# Notatki: mapy gęstości, kod projektu i warsztat ML

Nov 22, 2026 · @Mery

## Jak korzystać z tych notatek

Notatki mają trzy części, które warto czytać po kolei: najpierw **teoria** (dlaczego mapa gęstości w ogóle działa), potem **Twój kod** (jak ta teoria jest zaimplementowana i dlaczego tak), na końcu **warsztat** (jak prowadzić taki projekt i co jeszcze przemyśleć w Twoim).

**Skąd wiem, co jest w kodzie.** Nie mam dostępu do repozytorium (GitHub nie jest podłączony, a w projekcie nie ma plików). Część II odtworzyłem z naszych wcześniejszych rozmów: z promptu do potoku danych, z listingów i opisów w `30_data.tex` i `30_method.tex` oraz z wyników z 12.11 i 19.11. Opisuje więc to, co kod **ma** robić i co o nim napisałaś w pracy. Nazwy funkcji i szczegóły mogą się różnić. Jeśli wrzucisz repo (ZIP albo link), przejdę z Tobą plik po pliku i zaznaczę różnice.

**Jak się uczyć.** Po każdej sekcji teorii jest blok „Sprawdź się”: pytania, na które warto umieć odpowiedzieć na obronie. Jeśli nie umiesz, wróć do sekcji albo do wskazanego artykułu. Przy każdym wzorze najpierw czytaj zdanie, które mówi, co on znaczy; wzoru nie trzeba pamiętać, trzeba go rozumieć.

**Źródła.** Numery w nawiasach, np. \[3\], odsyłają do bibliografii na końcu. Wskazuję prace źródłowe (oryginalne artykuły), a nie blogi, poza jednym wyjątkiem opisanym w części III.

## I.1 Problem zliczania i cztery sposoby, żeby go rozwiązać

Zliczanie obiektów na zdjęciu można rozwiązać na cztery sposoby. Różnią się tym, **jakiej etykiety potrzebują** i **co model zwraca**. Twoja praca porównuje dwa z nich: detekcję (YOLO) i mapę gęstości (CSRNet).

| Paradygmat | Etykieta do treningu | Co zwraca model | Liczba = | Przykłady |
| --- | --- | --- | --- | --- |
| Detekcja | ramka wokół każdego obiektu | lista ramek z pewnością | liczba ramek powyżej progu | YOLO, Faster R-CNN \[12\] |
| Regresja globalna | jedna liczba na zdjęcie | jedna liczba | wynik wprost | CSNet \[14\] |
| Mapa gęstości | punkt w środku każdego obiektu | obraz „gęstości” | suma (całka) mapy | Lempitsky \[1\], MCNN \[2\], CSRNet \[3\] |
| Punkty / lokalizacja | punkt w każdym obiekcie | lista punktów | liczba punktów | P2PNet \[8\], LSC-CNN \[35\] |

**Detekcja** rozwiązuje trudniejsze zadanie, niż potrzeba: żeby policzyć kłosy, model musi wskazać dokładne granice każdego. Gdy obiekty się stykają i zasłaniają, granice są niejednoznaczne, a etap NMS (sekcja I.6) potrafi usunąć prawdziwe, nakładające się obiekty jako „duplikaty” \[17\].

**Regresja globalna** idzie w drugą skrajność: model widzi całe zdjęcie i zwraca jedną liczbę. Jest tania w etykietowaniu, ale model dostaje bardzo słaby sygnał (jedna liczba na 1 mln pikseli) i nie wiadomo, gdzie się myli.

**Mapa gęstości** jest pośrodku. Nie wymaga granic obiektów, tylko punktu, ale daje sygnał w każdym miejscu obrazu: model uczy się, że „tu jest trochę kłosa, tam nic”. Pomysł pochodzi z liczenia komórek pod mikroskopem i ludzi w tłumie \[1\], gdzie obiektów bywa setki albo tysiące, a detekcja zawodziła.

**Metody punktowe** to nowszy kierunek (od 2021). Model zwraca punkty zamiast rozmytej mapy, więc można policzyć i zlokalizować jednocześnie, bez sztucznego rozmywania etykiet \[8\]. Warto o nich wspomnieć w przeglądzie literatury jako o kierunku rozwoju.

**Najważniejsza intuicja całej pracy:** wybór paradygmatu to kompromis między tym, ile informacji wymagasz od modelu, a tym, jak dobrze model radzi sobie w trudnych warunkach. Twoja hipoteza robocza brzmiała: im gęściej, tym bardziej opłaca się nie wymagać granic. Twoje wyniki ją komplikują (część III.3) i to jest w porządku.

**Sprawdź się**

- Dlaczego do mapy gęstości wystarczy punkt, a do detekcji potrzebna jest ramka?
- Co model mapy gęstości „wie” o obrazie, czego nie wie model regresji globalnej?
- Podaj jedną sytuację, w której detekcja jest lepszym wyborem nawet przy dużej liczbie obiektów (podpowiedź: co, jeśli potrzebujesz rozmiaru każdego kłosa?).

## I.2 Czym formalnie jest mapa gęstości

Mapa gęstości to obraz tej samej wielkości co zdjęcie (albo pomniejszony), w którym **suma wartości w dowolnym obszarze równa się liczbie obiektów w tym obszarze**. Tak zdefiniowali ją Lempitsky i Zisserman w 2010 r. \[1\] i ta definicja jest fundamentem wszystkiego, co robisz.

**Krok 1: punkty.** Masz na zdjęciu N kłosów, każdy oznaczony punktem pᵢ (u Ciebie: środek ramki z GWHD).

**Krok 2: mapa referencyjna.** W każdym punkcie stawiasz małą „górkę”, czyli dwuwymiarowy rozkład Gaussa o sumie 1, i sumujesz je:

```latex
D(p) = \sum_{i=1}^{N} \mathcal{N}\!\left(p;\, p_i,\, \sigma^2 I\right),
\qquad
\sum_{p} D(p) = N
```

Czytaj to tak: wartość mapy w pikselu p to suma wkładów wszystkich kłosów, a każdy kłos wnosi łącznie dokładnie 1. Dlatego suma całej mapy to liczba kłosów, a suma w kwadracie wokół jednego kłosa to około 1.

**Krok 3: uczenie.** Sieć dostaje zdjęcie I i ma zwrócić mapę D̂ jak najbardziej podobną do D. Po treningu nie potrzebujesz już punktów: liczba kłosów to po prostu suma przewidzianej mapy.

```latex
\hat{c}(I) = \sum_{p} \hat{D}(p)
```

### Dlaczego to działa: cztery intuicje

1. **Liczenie staje się dodawaniem.** Suma jest liniowa: liczba kłosów na całym zdjęciu to suma liczb w jego kawałkach. Model nie musi „widzieć” całego zdjęcia naraz; wystarczy, że poprawnie oceni gęstość lokalnie. Z tego samego powodu możesz trenować na wycinkach 256×256, a testować na całych obrazach 1024×1024.
2. **Nakładanie się jest naturalne.** Dwa zachodzące na siebie kłosy to dwie górki, które się dodają; ich suma to nadal 2. Nie trzeba rozstrzygać, gdzie kończy się jeden, a zaczyna drugi. To jest teoretyczna przewaga nad detekcją.
3. **Sieć splotowa robi to samo wszędzie.** Splot stosuje te same wagi w każdym miejscu obrazu (równoważność względem przesunięcia). Model uczy się więc jednej lokalnej reguły: „jak wygląda okolica kłosa → ile gęstości tu postawić”.
4. **Sygnał jest gęsty.** Każdy piksel mapy jest celem uczenia, więc z jednego zdjęcia model dostaje tysiące sygnałów, a nie jedną liczbę jak w regresji globalnej.

### Pułapka, którą trzeba znać

Ponieważ liczy się tylko suma, **błędy mogą się znosić**. Model może postawić gęstość na liściach w jednym miejscu i pominąć kłosy w innym, a mimo to trafić z liczbą. MAE tego nie wychwyci. Dlatego w literaturze używa się miary GAME \[41\], która dzieli obraz na 4, 16, 64 kawałki i liczy błąd w każdym z osobna. U Ciebie najprostsza ochrona to **oglądanie map** dla kilku najlepszych i najgorszych zdjęć (część III).

W oryginale \[1\] model był liniowy na cechach ręcznych, a stratą była odległość MESA: największy błąd liczenia po wszystkich prostokątach obrazu. Od 2015 r. mapę przewiduje sieć splotowa, a stratą jest najczęściej błąd średniokwadratowy piksel po pikselu \[2, 3\].

**Sprawdź się**

- Dlaczego suma mapy referencyjnej równa się dokładnie liczbie kłosów? Co by się stało, gdyby Gauss przy krawędzi obrazu wystawał poza kadr?
- Wyjaśnij, dlaczego trening na wycinkach i test na pełnych obrazach jest w porządku dla mapy gęstości.
- Model ma MAE = 0 na zdjęciu. Czy to znaczy, że mapa jest dobra?

## I.3 Jak powstaje mapa referencyjna: jądra i sigma

Mapa referencyjna **nie jest prawdą o świecie**, tylko konwencją, którą sama wybierasz. Prawdziwa etykieta to zbiór punktów; Gauss to sposób, żeby zamienić te punkty w gładki cel, którego sieci łatwo się uczyć. Wybór jądra i σ wpływa na wyniki, co pokazało kilka prac \[9, 7\].

### Trzy rodzaje jądra

| Jądro | Jak liczone jest σ | Kiedy ma sens | U Ciebie |
| --- | --- | --- | --- |
| Stałe | jedno σ dla wszystkich obiektów | obiekty mniej więcej równej wielkości | σ = 10 px, wariant główny |
| Geometrycznie adaptacyjne (MCNN \[2\]) | σᵢ = β · średnia odległość do k najbliższych sąsiadów (β = 0,3, k = 3) | tłumy z perspektywą: gęsto = daleko = małe głowy | nie używane |
| Z ramek | σₓ, σᵧ proporcjonalne do szerokości i wysokości ramki | masz ramki i obiekty bardzo różnej wielkości albo wydłużone | wariant eksperymentalny |

Jądro adaptacyjne zakłada, że bliscy sąsiedzi oznaczają mały obiekt (bo jest daleko od kamery). W tłumie na ulicy to prawda. Na zdjęciu łanu z 1–3 m nad ziemią perspektywa prawie nie występuje, a bliscy sąsiedzi oznaczają po prostu gęsty siew. Dlatego to jądro nie pasuje do GWHD i dobrze, że go nie użyłaś. Warto to jednym zdaniem napisać w pracy.

Jądro z ramek jest Twoim pomysłem, który wykorzystuje to, że GWHD ma ramki, a nie tylko punkty. W tekście pracy jest wynik: 91% masy jądra mieści się w ramce, a 38% kłosów jest wydłużonych, więc okrągły Gauss jest dla nich przybliżeniem.

### Jak dobrać sigma

σ to kompromis:

- **Za małe σ:** każdy kłos to ostra szpilka. Cel jest prawie wszędzie zerowy, a błąd średniokwadratowy karze model za przesunięcie szpilki o 2 piksele tak samo, jak za całkowite pominięcie kłosa. Uczenie jest trudne i niestabilne.
- **Za duże σ:** górki zlewają się w plamę. Suma dalej się zgadza, ale model nie musi rozróżniać sąsiednich kłosów, a przy krawędzi wycinka część masy „ucieka”.

Reguła praktyczna: σ rzędu połowy promienia obiektu. Twoje uzasadnienie (mediana rozmiaru kłosa ok. 70 px, CSRNet używał σ = 10 dla TRANCOS i σ = 15 dla ShanghaiTech B \[3\]) jest rozsądne. Słabość: nie zbadałaś wrażliwości na σ, co uczciwie zapisałaś w ograniczeniach.

### Dwa szczegóły techniczne, o które może zapytać recenzent

**Normalizacja przy krawędzi.** Jeśli kłos leży 5 px od brzegu, część Gaussa wychodzi poza obraz i suma mapy byłaby mniejsza niż N. Dlatego każde jądro normalizujesz tak, żeby jego suma **wewnątrz** obrazu wynosiła 1. Wtedy suma mapy równa się liczbie kłosów zawsze, co sprawdza Twoja asercja.

**Zmniejszenie do 1/8.** CSRNet zwraca mapę 8 razy mniejszą w każdym wymiarze (128×128 dla obrazu 1024×1024). Mapę referencyjną trzeba zmniejszyć tak, żeby **suma się nie zmieniła**. Są dwie poprawne drogi: sumowanie w blokach 8×8 (sum pooling) albo wygenerowanie mapy od razu w małej rozdzielczości z punktów podzielonych przez 8 i σ/8. Zwykła interpolacja (resize) jest błędem, bo uśrednia wartości i zmniejsza sumę 64 razy. Wtedy trzeba by mnożyć przez 64, co robiły niektóre starsze implementacje CSRNet. Zauważ: σ = 10 px w pełnej rozdzielczości to tylko 1,25 piksela mapy wyjściowej.

### Nowsze podejście: w ogóle bez Gaussa

Część autorów uważa, że rozmywanie punktów Gaussem jest błędem samym w sobie. Autorzy DM-Count pokazali teoretycznie i empirycznie, że nakładanie Gaussów na adnotacje pogarsza generalizację, i zamiast tego porównują rozkłady transportem optymalnym \[7\]. Bayesian Loss \[6\] też nie buduje mapy referencyjnej. Więcej w sekcji I.5.

**W przeglądzie literatury i w dyskusji** napisz, że wybór Gaussa i σ to konwencja, którą krytykują nowsze prace \[6, 7\]. To jest jednocześnie jedno z ograniczeń pracy.

- **W „dalszych pracach”** wskaż zamianę straty na Bayesian Loss albo DM-Count jako naturalny eksperyment przy tej samej architekturze.
- **Jeśli jednak będziesz mieć wolne GPU**, wybierz Bayesian Loss. Jest prostsza od DM-Count (nie ma transportu optymalnego) i działa z tym samym szkieletem VGG. Testujesz ją jako jedną zmianę względem CSRNet, model wybierasz na walidacji według tej samej reguły co wcześniej, a test uruchamiasz raz. Wtedy to rzetelny dodatek, a nie szukanie lepszego wyniku po obejrzeniu testu.

**Sprawdź się**

- Dlaczego jądro geometrycznie adaptacyjne jest złym pomysłem dla zdjęć łanu z góry?
- Co się stanie z sumą mapy, jeśli zmniejszysz ją do 1/8 zwykłym `resize`?
- Ile wynosi σ w pikselach mapy wyjściowej CSRNet i co to znaczy dla rozdzielczości, z jaką model „widzi” pojedynczy kłos?

### 2. Bootstrap: czy różnica nie jest przypadkiem

**Co to jest:** sprawdzenie, jak bardzo wynik zależy od tego, że trafiły się akurat te zdjęcia testowe. Losujesz zdjęcia ze zwracaniem, liczysz różnicę MAE między CSRNet a YOLO i powtarzasz to 10 000 razy. Z tych powtórzeń dostajesz przedział, np. „YOLO jest lepsze o 6,1 kłosa, 95% przedział ufności: 5,4–6,8”.

### 3. Galeria błędów: dlaczego model się myli

**Co to jest:** wybierasz 5–10 zdjęć, na których każda metoda pomyliła się najbardziej, i patrzysz na nie: zdjęcie z ramkami z GT, obok detekcje YOLO, obok mapa CSRNet nałożona na zdjęcie.

## I.4 Architektura: dlaczego CSRNet wygląda tak, jak wygląda

CSRNet \[3\] to jedna głęboka kolumna: „przód” z gotowej sieci VGG-16 \[5\] i „tył” z sześciu splotów rozszerzonych. Każdy z tych wyborów odpowiada na konkretny problem poprzedników.

### Skąd się wziął

Poprzednik, MCNN \[2\], miał trzy równoległe kolumny z filtrami różnej wielkości: małe dla małych głów, duże dla dużych. Autorzy CSRNet pokazali, że te kolumny uczą się w praktyce prawie tych samych cech, więc zamiast trzech płytkich kolumn lepiej dać jedną głęboką \[3\]. Nazwa to skrót od *Congested Scene Recognition Network*.

### Przodek (front-end): VGG-16 do conv4\_3

- 10 warstw splotowych 3×3 i 3 warstwy max-pooling. Każdy pooling zmniejsza obraz 2 razy, więc razem 2³ = 8 razy. Stąd mapa wyjściowa 1/8.
- Wagi z ImageNet (transfer learning). Pierwsze warstwy wykrywają krawędzie, tekstury i kolory, które są przydatne niezależnie od zadania. Dzięki temu przy 3655 obrazach treningowych nie uczysz wszystkiego od zera.
- Dlatego obrazy normalizujesz średnią i odchyleniem ImageNet: wagi VGG „oczekują” danych w tej skali.

### Tył (back-end): sploty rozszerzone

Splot rozszerzony (dilated, atrous) to filtr 3×3 z „dziurami”: przy współczynniku 2 patrzy na piksele co drugi, więc pokrywa obszar 5×5 przy wciąż 9 wagach \[4\].

**Po co?** Model, żeby ocenić gęstość w punkcie, musi widzieć kontekst: cały kłos i jego sąsiadów. Obszar, który wpływa na jeden piksel wyjścia, to **pole recepcyjne**. Można je powiększyć kolejnym poolingiem, ale wtedy mapa spada do 1/16 i traci szczegóły. Splot rozszerzony powiększa pole recepcyjne bez zmniejszania mapy i bez dokładania parametrów.

**Policzmy to dla Twojej sieci** (dobre ćwiczenie na obronę):

| Etap | Pole recepcyjne (px obrazu wejściowego) |
| --- | --- |
| po conv4\_3 (koniec VGG) | 92 |
| każdy z 6 splotów rozszerzonych | +32 (2 × 2 × 8) |
| po całym back-endzie | ok. 284 |

Teoretyczne pole recepcyjne to ok. 284 px, czyli kilka kłosów o medianie 70 px. Efektywne pole recepcyjne jest wyraźnie mniejsze, bo piksele na brzegach mają znikomy wpływ \[31\]. Ciekawostka: pole 284 px jest większe niż Twój wycinek treningowy 256 px. W treningu brzegi „widzą” dopełnienie zerami, a w teście na pełnym obrazie prawdziwe sąsiedztwo. To jeden z argumentów za wariantem z wycinkiem 384.

### Wyjście

- Splot 1×1 do jednego kanału, **bez aktywacji**. Mapa może więc mieć wartości ujemne, a suma liczy je z minusem. Zwykle to drobny efekt, ale warto sprawdzić, ile ujemnej masy produkuje model (część III).
- Wagi tyłu inicjalizowane z N(0; 0,01), co jest zgodne z oryginalnym kodem CSRNet.

### Gdzie CSRNet jest dziś

CSRNet z 2018 r. jest klasycznym punktem odniesienia, a nie stanem techniki. Późniejsze prace dokładały wiele skal i kontekst (np. CAN \[38\]), inne funkcje straty (I.5) albo transformery. Do pracy inżynierskiej to dobry wybór: prosty, dobrze opisany, często używany jako baseline także dla kłosów \[14, 16\]. Na obronie warto powiedzieć to wprost, zanim zrobi to recenzent.

**Sprawdź się**

- Dlaczego wyjście CSRNet ma rozdzielczość 1/8 wejścia?
- Co daje splot rozszerzony w porównaniu z dodatkowym poolingiem?
- Dlaczego obrazy normalizujesz statystykami ImageNet, choć to zdjęcia pszenicy?

## I.5 Funkcje straty: czego model się właściwie uczy

Funkcja straty decyduje, co model uważa za „dobrą” mapę. Używasz klasycznej straty CSRNet: błędu średniokwadratowego piksel po pikselu. Warto rozumieć jej założenia, bo tłumaczą część Twoich wyników.

### Strata pikselowa MSE (Twoja)

```latex
L = \frac{1}{B\,|P|} \sum_{i=1}^{B} \sum_{p \in P} \left( \hat{D}_i(p) - s\, D_i(p) \right)^2, \qquad s = 100
```

Czytaj: dla każdego piksela mapy porównaj przewidywanie z celem, podnieś różnicę do kwadratu, uśrednij po pikselach i obrazach w paczce. Model nie liczy kłosów wprost; uczy się odtwarzać rozmyte górki. Poprawna liczba jest skutkiem ubocznym dobrej mapy.

**Po co mnożnik s = 100?** Wartości mapy referencyjnej są bardzo małe (masa 1 rozciągnięta na kilkanaście pikseli, a większość pikseli to zero). Strata i gradienty są wtedy rzędu 10⁻⁵ i sieć inicjalizowana losowo łatwo utyka w trywialnym rozwiązaniu „wszędzie zero”. Pomnożenie celu podnosi skalę sygnału. Przy liczeniu liczby kłosów dzielisz z powrotem przez s. Zysk ze skalowania opisano w literaturze (cytujesz to w pracy jako li2020curriculum).

**Ukryte założenia MSE, które warto znać:**

1. **Piksele są niezależne.** Przesunięcie górki o 2 piksele jest karane prawie jak pominięcie kłosa i postawienie fałszywego obok. Strata nie wie, że „prawie w dobrym miejscu” to prawie dobrze.
2. **Cel jest pewny.** A on jest konwencją z wybranym σ (I.3). Model uczy się też Twojego σ, a nie tylko kłosów.
3. **Kwadrat faworyzuje średnią.** Gdy model nie jest pewny, MSE nagradza przewidywanie średniej. Przy rzadko widzianych bardzo gęstych fragmentach model przewiduje wartości bliższe typowym, czyli **zaniża**. To jedna z przyczyn systematycznego zaniżania, które widzisz przy >54 kłosach (I.6).

### Alternatywy (do przeglądu literatury i „dalszych kierunków”)

| Strata | Pomysł w jednym zdaniu | Czy potrzebuje mapy Gaussa |
| --- | --- | --- |
| MSE pikselowe \[2, 3\] | odtwórz rozmytą mapę piksel po pikselu | tak |
| Bayesian Loss \[6\] | każdy oznaczony punkt powinien „dostać” łącznie masę 1 z pikseli w swoim otoczeniu | nie |
| DM-Count \[7\] | porównaj rozkład masy z rozkładem punktów transportem optymalnym, plus strata liczby i wygładzenia | nie |
| Strata liczby (count loss) | porównaj tylko sumy | nie, ale sama daje słaby sygnał |

Intuicja transportu optymalnego: wyobraź sobie masę przewidzianą jako piasek, a punkty jako dołki. Strata to minimalna „praca” przesypania piasku do dołków. Przesunięcie o 2 piksele kosztuje mało, pominięcie kłosa kosztuje dużo. To naprawia założenie 1 z listy powyżej.

**Wniosek dla Ciebie:** zamiana MSE na Bayesian Loss albo DM-Count przy tej samej architekturze to czysty eksperyment typu „jedna zmiana naraz”. Oba mają publiczny kod. To dobry kandydat na „dalsze prace”, a jeśli będzie czas i GPU, na dodatkowy wariant (część III.4).

- Twoja praca ocenia klasyczną metodę map gęstości, a CSRNet z MSE to wersja, którą zna każdy recenzent i do której odnoszą się porównania w literaturze.
-

**Sprawdź się**

- Dlaczego bez mnożnika s model może się nauczyć przewidywać same zera?
- Model przewidział idealne górki, ale każdą przesuniętą o 3 piksele. Jaka będzie strata MSE, a jaki błąd liczenia?
- Jak MSE może przyczyniać się do zaniżania na bardzo gęstych zdjęciach?

## I.6 Skala, nasycenie i detekcja kontra gęstość

Dwa zjawiska najmocniej kształtują Twoje wyniki: **wrażliwość na skalę obiektów** i to, **jak dobrze nowoczesny detektor radzi sobie przy gęstości, która występuje w GWHD**.

### Skala i „nasycenie” predykcji

Twój model bazowy nie przewidywał więcej niż ok. 100 kłosów na zdjęcie, nawet gdy było ich 150–180. Mechanizm jest taki:

1. Model uczy się lokalnej reguły „wygląd okolicy → gęstość” (I.2).
2. W bardzo gęstych zdjęciach kłosy są zwykle **mniejsze** (inna odmiana, faza, wysokość kamery) i ciasno upakowane. Taki wygląd jest w danych treningowych rzadki.
3. Na nieznanym wyglądzie model przewiduje gęstość typową dla tego, co znał, a MSE dodatkowo ciągnie do średniej (I.5). Efekt: sufit.

**Augmentacja skali** (Twój profil `geom_scale`, współczynnik λ z zakresu 0,6–1,4) sztucznie tworzy przykłady z mniejszymi i większymi kłosami. Przy λ < 1 wycinasz większy obszar i zmniejszasz go do 256 px, więc w kadrze jest więcej mniejszych kłosów. Na walidacji MAE w grupie >54 spadło z 29,5 do 12,3. To podręcznikowy przykład, że augmentacja powinna odtwarzać zmienność, która naprawdę występuje między domenami \[40\]. Problem skali jest centralnym tematem literatury o liczeniu: stąd wielokolumnowy MCNN \[2\] i modele z kontekstem wieloskalowym \[38\].

Uwaga: na **teście** `geom_scale` (z harmonogramem cosinusowym) wypadł gorzej niż `crop_only`. To ważny wynik, omówiony w części III.3.

### Dlaczego detekcja „powinna” przegrywać przy dużej gęstości

Detektor zwraca wiele kandydatów na jeden obiekt. Etap **NMS** (non-maximum suppression) zostawia ramkę o najwyższej pewności i usuwa te, które nakładają się z nią bardziej niż próg IoU. Przy ciasno upakowanych, zachodzących na siebie obiektach NMS usuwa także **prawdziwe** obiekty, co zaniża liczbę \[17, 18\]. Do tego obiekty częściowo zasłonięte mają niską pewność i odpadają na progu.

### Dlaczego w Twoich danych tak się nie stało

YOLO26m miał MAE ok. 40% niższe niż najlepszy CSRNet, także w grupie >54. Możliwe wyjaśnienia, które warto rozważyć w dyskusji:

- **„Gęsto” w GWHD to nie „gęsto” w tłumie.** Na zdjęciu testowym jest średnio ok. 49 kłosów, a mediana kłosa ma ok. 70 px. W zbiorach tłumów, dla których wymyślono mapy gęstości, są setki lub tysiące głów po kilka pikseli. Kłosy są dużymi obiektami, które detektor łatwo obrysowuje. Punkt, w którym mapa gęstości zaczyna wygrywać, może leżeć poza zakresem GWHD.
- **YOLO26 ma głowicę bez NMS.** Model ma dwie głowice, z których jedna (one-to-one) pozwala na wnioskowanie bez NMS \[19\]. Ale uwaga: w bibliotece Ultralytics predykcja i walidacja domyślnie używają głowicy one-to-many z NMS, a tryb bez NMS trzeba włączyć parametrem nms=False. **Sprawdź, którego trybu użyłaś**, i napisz to w pracy. Jeśli NMS był, warto opisać próg IoU.
- **Nierówne warunki.** YOLO ma wbudowane bogate augmentacje (mozaika, skala, HSV), pretrening na COCO dla tego samego zadania (detekcja), nowocześniejszą architekturę z 2026 r. i próg pewności dobrany na walidacji. CSRNet to architektura z 2018 r. trenowana 60 epok na T4. Porównujesz więc bardziej „konkretne implementacje” niż „paradygmaty”. To nie jest wada, jeśli tak to nazwiesz.
- **Literatura jest niejednoznaczna.** W pracy CSNet \[14\] na GWHD 2021 CSRNet miał MAE 5,88, a YOLOv8 8,96, czyli odwrotnie niż u Ciebie. Twoje MAE CSRNet na teście (ok. 15) jest też wyraźnie wyższe niż tamto. Sprawdzone (22.11): CSNet używa losowego podziału 80/10/10 (5206/651/652 obrazów) i obrazów przeskalowanych do 512×512, więc ich test pochodzi z tych samych pól co trening. Tych liczb nie da się wprost porównać z Twoim testem na nowych polach (szczegóły w III.3 pkt 2).

**Sprawdź się**

- Wyjaśnij własnymi słowami, skąd brał się „sufit” ok. 100 kłosów i dlaczego augmentacja skali go usunęła.
- Jak NMS może zaniżać liczbę obiektów? Co robi głowica one-to-one w YOLO26?
- Recenzent pyta: „Skoro YOLO wygrało, to po co mapy gęstości?”. Jakie trzy argumenty podasz?

## I.7 Domeny, przesunięcie rozkładu i metryki

GWHD 2021 jest zbiorem do testowania **generalizacji na nowe domeny**, a nie zwykłym zbiorem z losowym podziałem. To zmienia, jak trzeba czytać wyniki.

- Twój podział (oficjalny): pola treningowe, walidacyjne i testowe są różne. Model testujesz na polach, z których nie widział ani jednego zdjęcia. To właśnie nazywam „nowymi polami”.
- Podział w CSNet (losowy): autorzy wymieszali wszystkie zdjęcia i losowo wybrali 80% do treningu, 10% do walidacji i 10% do testu. Prwie każde zdjęcie testowe pochodzi więc z pola, z którego model widział dziesiątki innych zdjęć. To nazywam „znanymi polami”.

Analogia: Ty sprawdzasz model na egzaminie z nowymi zadaniami, a CSNet na egzaminie z zadań bardzo podobnych do tych z ćwiczeń. Ten drugi jest dużo łatwiejszy. ooo, to warto opisać dalczego tak robie, że dlatego ze jak pojedziemy na zawody to nie mamy nigdy wczesniej tego pola konkretnego, tak samo w sumie w praktycznym zastosowaniu - odnieść sie do tej "złej" pracy

### Domeny w GWHD 2021

Domena to jedna kampania pomiarowa: konkretne miejsce, rok, kamera, odmiana, faza rozwoju. Zbiór ma ponad 6000 obrazów 1024×1024 i ponad 300 tys. kłosów \[13\]. W oficjalnym podziale domeny treningowe, walidacyjne i testowe są **rozłączne**: model jest oceniany na polach, których nigdy nie widział. Twoje liczby kontrolne: train 3655 obrazów z 18 domen, walidacja 1476 z 11, test 1381 z 18.

Konsekwencja: wynik testowy mierzy nie tylko „jak dobrze model liczy”, ale „jak dobrze przenosi się na nowe pola”. Uczenie maszynowe zakłada, że dane treningowe i testowe pochodzą z tego samego rozkładu. Tu to założenie jest celowo złamane.

### Dwa przesunięcia w Twoich danych

| Grupa (liczba kłosów) | Walidacja | Test |
| --- | --- | --- |
| ≤ 34 | 78% (1156) | 31% (421) |
| 35–54 | 18% (266) | 32% (440) |
| > 54 | 4% (54) | 38% (521) |

1. **Przesunięcie wyglądu** (inne pola, kamery, fazy) → błąd na nowych domenach jest wyższy.
2. **Przesunięcie gęstości** (tabela) → walidacja to głównie rzadkie łany, test głównie gęste. Ponieważ błąd bezwzględny rośnie z liczbą obiektów, samo to przesunięcie podnosi MAE testowe.

To tłumaczy, dlaczego walidacyjne MAE ok. 3–4 zamieniło się w testowe ok. 15. Przy wyborze modelu na takiej walidacji można trafić w model gorszy na teście. W literaturze o generalizacji domen ten problem opisano wprost: wybór modelu jest nietrywialny, a metoda bez określonego sposobu wyboru modelu jest niekompletna \[20\].

### Metryki: co każda mówi

```latex
\mathrm{MAE} = \tfrac{1}{N}\sum_i |\hat{y}_i - y_i|, \qquad
\mathrm{RMSE} = \sqrt{\tfrac{1}{N}\sum_i (\hat{y}_i - y_i)^2}, \qquad
\bar{e} = \tfrac{1}{N}\sum_i (\hat{y}_i - y_i)
```

| Metryka | Co mówi | Na co uważać |
| --- | --- | --- |
| MAE | o ile średnio się mylisz (w kłosach) | rośnie z liczbą obiektów, więc grupy o różnej gęstości nie są porównywalne wprost |
| RMSE | jak MAE, ale duże błędy ważą bardziej | RMSE ≥ MAE zawsze; RMSE dużo większe od MAE = kilka katastrofalnych zdjęć (u Ciebie Terraref) |
| Błąd ze znakiem (bias) | czy systematycznie zaniżasz (−) czy zawyżasz (+) | gdy |
| Błąd względny (rMAE = MAE / średnia liczba) | błąd w procentach | pozwala porównywać grupy i zbiory; warto go dodać |
| R² i wykres rozrzutu | jak dobrze predykcja śledzi prawdę | wysokie R² nie wyklucza stałego przesunięcia |

W fenotypowaniu roślin często używa się też **wykresu Blanda–Altmana** \[27\]: na osi X średnia z predykcji i prawdy, na osi Y ich różnica. Od razu widać, czy błąd rośnie z gęstością, a to jest Twoje pytanie badawcze. To dobry kandydat na jeden rysunek w wynikach.

**Grupowanie po prawdziwej liczbie, nie po przewidzianej.** Dobrze to robisz: progi z tercyli zbioru treningowego (34 i 54), przypisanie po liczbie referencyjnej. Grupowanie po predykcji miałoby inną interpretację i inny rozkład błędów.

**Sprawdź się**

- Dlaczego MAE w grupie >54 będzie wyższe niż w ≤34, nawet jeśli model jest „równie dobry” w obu? Jak to pokazać uczciwie?
- Co znaczy, że RMSE wynosi 45, a MAE 20 w jednej domenie?
- Dlaczego walidacja nie przewiduje dobrze wyniku testowego w GWHD 2021?

## I.8 Liczenie kłosów w literaturze: gdzie jest Twoja praca

Liczenie kłosów to dojrzały temat: są prace detekcyjne, gęstościowe i regresyjne, a od 2020 r. wspólny zbiór GWHD. Twój wkład nie polega na nowej metodzie, tylko na **kontrolowanym porównaniu i analizie błędów według gęstości**.

| Praca | Co zrobiła | Dlaczego ważna dla Ciebie |
| --- | --- | --- |
| Lu i in. 2017, TasselNet \[11\] | liczenie wiech kukurydzy przez regresję lokalnych liczb | pokazuje, że idea „gęstości” działa w rolnictwie; dobra do przeglądu |
| Madec i in. 2019 \[12\] | gęstość kłosów z RGB detektorem Faster R-CNN; ręczne liczenie ma ok. 10% błędu | motywacja (koszt i błąd ręcznego liczenia) i przykład podejścia detekcyjnego |
| Sadeghi-Tehran i in. 2019, DeepCount \[39\] | liczenie kłosów z segmentacji i CNN | inne podejście, ten sam problem |
| David i in. 2020/2021, GWHD \[13\] | wspólny zbiór z wielu krajów, domeny rozłączne, konkurs | Twoje dane; tłumaczy, dlaczego test jest trudny |
| Guo 2023, WHCNet \[15\] | mapa gęstości dla kłosów | przykład błędu metodycznego: cięcie obrazów przed podziałem to przeciek danych; Ty tego unikasz |
| Zhang i in. 2024 \[16\] | metoda map gęstości dla kłosów | najbliższa Twojej metodzie, aktualna |
| Li i in. 2024, CSNet \[14\] | sieć nadzorowana tylko liczbą; tabela porównań na GWHD 2021 | podaje MAE CSRNet 5,88 i YOLOv8 8,96, czyli wynik odwrotny do Twojego; trzeba się do tego odnieść |

**Jak to wykorzystać w pracy:** w przeglądzie literatury nie wyliczaj prac po kolei, tylko ułóż je wokół pytań: (1) jakie paradygmaty istnieją, (2) co wiadomo o porównaniu detekcji i gęstości, (3) jakie są typowe błędy metodyczne. Ostatni akapit przeglądu powinien mówić, czego brakuje: „brak kontrolowanego porównania z analizą błędu względem zagęszczenia na oficjalnym podziale GWHD 2021”. To uzasadnia Twoją pracę.

**Sprawdź się**

- Jednym zdaniem: co nowego wnosi Twoja praca względem CSNet i Zhang 2024?
- Na czym polegał przeciek danych w WHCNet i jak Twój potok mu zapobiega?

## II.1 Mapa potoku

Kod to jeden potok z dwiema ścieżkami: wspólne wczytanie danych, osobno CSRNet i YOLO, potem ta sama ewaluacja na tych samych obrazach. Kolejne podrozdziały idą po tym schemacie od góry do dołu.

&#91;embedded content: potok projektu · dwie ścieżki, wspólna ewaluacja\]

Wspólne wejście i wspólne wyjście to warunek uczciwego porównania: metody różnią się tylko środkową częścią.

## II.2 Dane: wczytanie i kontrola

Pierwszy etap zamienia surowe wydanie GWHD 2021 w listę (obraz, punkty, domena), której można ufać. Większość decyzji tutaj to obrona przed cichymi błędami danych.

| Decyzja | Dlaczego |
| --- | --- |
| Najpierw kopia z Hugging Face (Parquet), potem oryginalne wydanie z Zenodo (CSV + obrazy z archiwum) | oryginał jest źródłem cytowanym w literaturze; Parquet czyta się bez rozpakowywania tysięcy JPEG-ów na Dysk Google |
| Format ramek `[x, y, w, h]` sprawdzony na danych | karta zbioru na HF błędnie podawała xyxy; zły format przesunąłby wszystkie punkty i nikt by tego nie zauważył w liczbach |
| Asercje liczb kontrolnych (obrazy, ramki, puste obrazy, domeny w każdym podziale) | jeśli coś się zgubi przy wczytywaniu, program się zatrzyma zamiast liczyć na złych danych |
| Oficjalny podział bez zmian, asercja rozłączności domen | porównywalność z literaturą; brak przecieku między podziałami |
| Obrazy bez kłosów zostają (mapa z samych zer) | model musi się nauczyć mówić „0”; usunięcie byłoby cichym ułatwieniem |
| Ramki przycięte do obrazu, poprawione błędne nazwy plików, znany duplikat w Terraref\_2 zostaje | zasada „nie poprawiaj danych po cichu”: każda korekta jest jawna i opisana w pracy |

Do sprawdzenia: w pracy test ma 1381 obrazów, a w analizie z 19.11 było 1382. Jedno z nich to literówka albo różnica w wczytywaniu; trzeba to ujednolicić.

## II.3 Mapy gęstości w kodzie (`density.py`)

Ten moduł implementuje teorię z I.2 i I.3: punkty → mapa o sumie równej liczbie kłosów.

1. **Środek ramki:** cx = x + w/2, cy = y + h/2.
2. **Jądro:** stały Gauss σ = 10 px albo wariant z ramek (σ osobno w poziomie i pionie, z szerokości i wysokości ramki).
3. **Normalizacja przy krawędzi:** każde jądro ma sumę 1 wewnątrz kadru.
4. **Rozdzielczość 1/8** z zachowaniem sumy (sumowanie bloków 8×8 albo generowanie od razu w małej skali; w prompcie zostawiłaś wybór modelowi, więc sprawdź w kodzie, które wybrano, i nazwij to w pracy).
5. **Asercja:** |suma mapy − liczba punktów| < 10⁻³ dla każdego obrazu.

## II.4 Próbka treningowa i augmentacja (`dataset.py`)

Najważniejsza zasada całego modułu: **przekształcenia geometryczne wykonuje się na obrazie i na punktach, a mapę generuje się dopiero z punktów po przekształceniu.** Nie odbija się ani nie wycina gotowej mapy, bo przy obrocie i skalowaniu mapa przestałaby pasować do obrazu albo straciłaby sumę.

Kolejność w `__getitem__` dla zbioru treningowego (profil `geom_scale`):

1. Wczytaj obraz 1024×1024 i punkty.
2. Wylosuj skalę λ z U\[0,6; 1,4\], wytnij losowy kwadrat o boku round(256/λ) i przeskaluj go do 256×256. Punkty mnożysz przez λ.
3. Zostaw tylko kłosy, których **środek** leży w wycinku (świadoma decyzja: kłos przecięty krawędzią liczy się tam, gdzie ma środek).
4. Losowe odbicie poziome (p = 0,5) i obrót o wielokrotność 90°, na obrazie i punktach jednocześnie.
5. Wygeneruj mapę z punktów po przekształceniu, zmniejsz do 32×32.
6. Znormalizuj obraz statystykami ImageNet.

Profile: `crop_only` (sam losowy wycinek 256), `thesis_aug` (wycinek + odbicie + jasność i kontrast ±15%; zmiany fotometryczne nie ruszają mapy), `geom_scale` (opisany wyżej), wariant z wycinkiem 384. Walidacja i test: pełny obraz 1024×1024, bez żadnej losowości, mapa 128×128.

**Dlaczego wycinki, a nie całe obrazy?** Pamięć GPU T4 i liczba aktualizacji: z każdego obrazu w każdej epoce bierzesz inny fragment, więc model widzi więcej różnych przykładów. Zmniejszanie całych obrazów (resize 1024 → 512) odrzuciłaś, bo kłosy tracą szczegóły. Augmentacja dzieje się w locie (online), więc na dysku nie ma kopii.

**Powtarzalność:** ziarno z konfiguracji i `worker_init_fn`, żeby każdy proces wczytujący dane miał własne, ale odtwarzalne losowanie.

## II.5 Model (`model.py`)

Kod jest krótki, bo architektura jest gotowa (to zgodne z założeniem pracy: wkład to potok i porównanie, nie nowa sieć).

```python
class CSRNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        # conv1_1 ... conv4_3: 10 conv layers, 3 max-pool layers
        self.frontend = vgg16(weights=weights).features[:23]
        layers, in_ch = [], 512
        for out_ch in (512, 512, 512, 256, 128, 64):
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2),
                       nn.ReLU(inplace=True)]
            in_ch = out_ch
        self.backend = nn.Sequential(*layers)
        self.output = nn.Conv2d(in_ch, 1, 1)

    def forward(self, x):
        return self.output(self.backend(self.frontend(x)))
```

Linia po linii:

- `features[:23]`: pierwsze 23 moduły VGG-16 w torchvision to 10 splotów z ReLU i 3 poolingi, do conv4\_3 włącznie. Czwarty pooling (który dałby 1/16) jest odcięty.
- `padding=2, dilation=2`: splot 3×3 rozszerzony 2 razy obejmuje 5×5, więc dopełnienie 2 zachowuje rozmiar mapy.
- `(512, 512, 512, 256, 128, 64)`: konfiguracja „B” z artykułu CSRNet \[3\].
- `self.output`: splot 1×1 do jednego kanału, bez ReLU (mapa może mieć ujemne wartości).
- Inicjalizacja tyłu z N(0; 0,01) jest w osobnej funkcji, której nie ma na listingu.

## II.6 Trening (`train.py` + plik YAML)

| Ustawienie | Wartość | Uzasadnienie |
| --- | --- | --- |
| Strata | MSE pikselowe, cel × 100 | jak w CSRNet; skalowanie przeciw zerowym gradientom (I.5) |
| Optymalizator | Adam \[33\], η = 10⁻⁵, bez weight decay | mniej wrażliwy na dobór kroku niż SGD z 10⁻⁶ z oryginału; sprawdzony testem przeuczenia jednej paczki |
| Harmonogram | stały albo cosinusowy \[32\] | cosinus wprowadzony, bo walidacja mocno skakała między ocenami |
| Paczka, epoki | 4 wycinki, 60 epok, jeden wycinek z każdego obrazu na epokę | limit pamięci T4 i czasu (ok. 6,5 h na trening) |
| Walidacja | co 2 epoki na wszystkich 1476 obrazach w pełnej rozdzielczości | warunki jak przy ocenie końcowej; brak błędów brzegowych z cięcia |
| Punkty kontrolne | najlepszy wg MAE walidacji + ostatni; ze stanem optymalizatora, RNG i konfiguracją | wznowienie po rozłączeniu Colaba daje identyczny przebieg |
| Determinizm | ziarna Python/NumPy/PyTorch, deterministyczny cuDNN | powtarzalność (pełna tylko na tym samym sprzęcie i wersjach) |

Kod jest skryptowy (`python train.py --config ...`), a nie w notebooku. Dzięki temu ten sam kod pójdzie w kolejce SLURM na PLGrid bez przepisywania, a każdy wynik ma przypisaną konfigurację i commit.

## II.7 Ewaluacja, grupy i YOLO

**Ewaluacja.** Liczba kłosów = suma mapy / 100. Skrypt liczy MAE, RMSE i bias dla całego zbioru, każdej domeny i każdej grupy, oraz zapisuje CSV z wierszem na obraz (domena, prawda, predykcja, grupa). Ten CSV jest najcenniejszym plikiem projektu: z niego zrobisz każdą analizę błędów i test statystyczny bez ponownego uruchamiania modelu. **Blokada testu:** skrypt nie przetworzy zbioru testowego bez jawnej flagi. To świetna praktyka, warto się nią pochwalić na obronie.

**Grupy.** Progi z tercyli rozkładu liczby kłosów na zbiorze **treningowym** (≤34, 35–54, >54), zapisane do JSON. Test nie wpływa na progi.

**YOLO.** Te same podziały wyeksportowane do formatu Ultralytics (plik `.txt` na obraz: `klasa cx cy w h` znormalizowane do \[0, 1\]; pusty plik dla obrazu bez kłosów; `data.yaml`). Model YOLO26m w dwóch wariantach augmentacji (`default` i `geom`). Liczba kłosów = liczba detekcji powyżej progu pewności, a próg wybrany na walidacji (najniższe MAE). Walidacja i test na pełnych obrazach. mAP tylko dla YOLO, w osobnej tabeli.

Dobrze, że próg pewności dobierasz na walidacji: domyślny próg detektora jest strojony pod mAP, a nie pod liczenie, i potrafi dawać duży systematyczny błąd. Ten sam wymóg warto stosować do progu IoU w NMS (jeśli był użyty).

## II.8 Testy poprawności, eksperymenty i wyniki

Twój potok ma solidną warstwę kontroli, a seria eksperymentów doprowadziła do wyniku, który jest ciekawszy, niż planowałaś: **model najlepszy na walidacji okazał się gorszy na teście**.

### Testy poprawności (z rozdziału Metoda)

- Suma każdej mapy równa liczbie kłosów dla obu jąder, także po skali, odbiciu i obrocie.
- Zgodność mapy z obrazem po augmentacji: maksimum mapy na przekształconym kłosie w 93,2% (odbicie) i 87,8% (obrót) przypadków, wobec 15,4% w próbie kontrolnej z celowo błędnym obrotem. To jest wzorowy test: ma **kontrolę negatywną**, która pokazuje, że test umie wykryć błąd.
- Wznowienie treningu daje identyczną historię jak trening bez przerwy.
- Predykcje osobnego skryptu oceniającego są identyczne z zapisanymi w treningu.
- Krótki trening (32 obrazy, 40 epok) i przeuczenie jednej paczki: dowodzą, że model jest w stanie się uczyć.

### Protokół: jedna zmiana naraz

Każdy wariant różni się od poprzedniego jedną rzeczą, z hipotezą zapisaną przed treningiem. Pełne przeszukanie kombinacji było niemożliwe (6,5 h na trening). Takie badanie to badanie ablacyjne.

| Wariant (walidacja, 1 ziarno) | MAE | RMSE | MAE dla >54 |
| --- | --- | --- | --- |
| `crop_only` (bazowy) | 3,77 | 8,10 | 29,5 |
| + odbicie, jasność, kontrast (`thesis_aug`) | 3,91 | 8,47 | 32,0 |
| + skala 0,6–1,4, odbicia, obroty (`geom_scale`) | 3,13 | 5,33 | 12,3 |

Dalej: harmonogram cosinusowy, jądro z ramek, wycinek 384, a na końcu 3 ziarna dla najlepszych. Z trzech ziaren: MAE walidacji 3,85 ± 0,12 (bazowy) → 3,28 ± 0,05 (wybrany), RMSE 8,42 → 5,50.

### Wyniki testowe (19.11)

| Model | MAE walidacja | MAE test | RMSE test | Bias test |
| --- | --- | --- | --- | --- |
| YOLO26m `geom` | — | 9,13 | 12,08 | −7,2 |
| YOLO26m `default` | — | 9,71 | 12,72 | −8,3 |
| CSRNet `crop_only` (3 ziarna) | 3,85 | 15,26 ± 0,3 | 20,5 | −10,4 |
| CSRNet `geom_scale` + cosinus (3 ziarna) | 3,28 | 17,65 ± 0,5 | 28,3 | −8,5 |

Co z tego widać:

1. **Kolejność CSRNet odwraca się między walidacją a testem.** Na walidacji `geom_scale` jest lepszy o ok. 0,6 MAE, na teście gorszy o ok. 2,4. Różnica jest kilka razy większa niż rozrzut między ziarnami, więc to nie szum.
2. **Pogorszenie jest skupione.** Domeny KSU\_1–4 (zaniżanie do −34 … −44) i Terraref (zawyżanie, RMSE 41–50 przy MAE 18–30, czyli pojedyncze katastrofalne obrazy). W gęstych domenach UQ `geom_scale` wyraźnie pomaga (UQ\_8: 34 → 17–23).
3. **Wszystkie modele zaniżają przy dużej gęstości**, a CSRNet zawyża na bardzo rzadkich obrazach Terraref.
4. **YOLO wygrywa wszędzie poza nielicznymi domenami**, ale zysk z augmentacji `geom` u YOLO (0,58 MAE) przy jednym ziarnie mieści się w możliwym szumie.

Interpretację tych wyników i to, co z nimi zrobić, opisuje część III.3.

## III.1 Zasady prowadzenia projektu ML

Dobry projekt ML to w większości dyscyplina eksperymentu, a nie wybór modelu. Poniższe zasady są ułożone w kolejności, w jakiej przydają się w projekcie. Przy każdej jest ocena, jak wypada Twój.

| # | Zasada | Po co | U Ciebie |
| --- | --- | --- | --- |
| 1 | Zapisz pytanie, hipotezę i kryterium sukcesu przed eksperymentami | żeby nie dopasowywać pytania do wyników | jest (hipoteza o gęstości, grupy, kryterium wyboru) |
| 2 | Najpierw obejrzyj dane | błędy formatu, duplikaty i anomalie wychodzą tylko przy patrzeniu \[28\] | jest (xywh, duplikat, ramki poza obrazem) |
| 3 | Zacznij od **trywialnego** punktu odniesienia | mówi, ile w ogóle daje model | **brakuje**: zobacz niżej |
| 4 | Sprawdź potok na małej skali: przeucz jedną paczkę | błędy w kodzie wychodzą w minutach, nie po 6 h | jest |
| 5 | Testy danych z kontrolą negatywną | test, który zawsze przechodzi, niczego nie dowodzi | jest, wzorowo |
| 6 | Jedna zmiana naraz, hipoteza przed treningiem | wiadomo, co zadziałało | jest |
| 7 | Test używany raz, po wyborze modelu | wynik testowy nie jest optymistycznie zawyżony \[22\] | jest, z blokadą w kodzie |
| 8 | Kilka ziaren, wynik jako średnia ± rozrzut | różnice mniejsze od szumu nic nie znaczą \[23\] | CSRNet tak, YOLO **nie** |
| 9 | Każdy wynik = konfiguracja + commit + log | odtwarzalność i uczciwość \[24\] | jest |
| 10 | Patrz na predykcje, nie tylko na liczby | metryka mówi „ile”, obraz mówi „dlaczego” | częściowo (tabele domen), brakuje obrazków |
| 11 | Pisz na bieżąco | decyzje pamięta się tydzień | jest (raport eksperymentów, 1270 linii) |

### Trywialny punkt odniesienia: dlaczego go potrzebujesz

Najprostszy „model” przewiduje dla każdego zdjęcia **średnią liczbę kłosów ze zbioru treningowego**. Jego MAE na teście mówi, jaki błąd jest „za darmo”. Jeśli wynosi np. 20, to MAE 15 dla CSRNet oznacza, że model zrobił niewiele, a MAE 9 dla YOLO, że zrobił dużo. Bez tej liczby czytelnik nie ma skali. To 10 linii kodu na Twoim pliku CSV, bez GPU. Warto też podać błąd względny (MAE / średnia liczba kłosów), bo ułatwia porównanie z innymi zbiorami.

### Typowe błędy, których uniknęłaś

Warto je wymienić na obronie, bo pokazują świadomość metodologiczną:

- **Przeciek danych** (informacja z testu w treningu albo w wyborze modelu). To jedna z głównych przyczyn kryzysu powtarzalności w naukach używających ML: Kapoor i Narayanan znaleźli go w co najmniej 294 pracach z 17 dziedzin \[21\]. U Ciebie: oficjalny podział, rozłączne domeny, cięcie wycinków dopiero po podziale, progi grup z treningu.
- **Strojenie na teście.** Wybór epoki, wariantu albo progu na podstawie testu zawyża wynik \[22\]. U Ciebie: wszystko na walidacji.
- **Augmentacja walidacji lub testu.** U Ciebie: brak.
- **Twierdzenia bez ablacji.** „Nasza metoda jest lepsza” bez pokazania, który element daje zysk, to częsty problem w publikacjach ML \[29\]. U Ciebie: jedna zmiana naraz.

## III.2 Statystyka i powtarzalność: kiedy różnica jest prawdziwa

Różnica między dwoma MAE jest wynikiem dopiero wtedy, gdy jest większa niż losowość. W Twoim projekcie są dwa źródła losowości i trzeba pokazać oba.

### Źródło 1: losowość treningu (ziarna)

Ten sam model z innym ziarnem daje inny wynik: inna kolejność danych, inne wycinki, inna inicjalizacja. Bouthillier i in. pokazali, że ta zmienność często jest porównywalna z różnicami, które publikacje ogłaszają jako postęp \[23\]. U Ciebie: CSRNet ma 3 ziarna (rozrzut 0,3–0,5 MAE na teście), YOLO jedno. Dlatego zysk YOLO `geom` nad `default` (0,58) jest na razie niepewny.

### Źródło 2: losowość danych testowych

Gdybyś miała inne 1381 zdjęć z tych samych pól, MAE byłoby trochę inne. To mierzy się **bootstrapem** \[26\]: losujesz ze zwracaniem zdjęcia testowe, liczysz statystykę, powtarzasz 10 000 razy i bierzesz 2,5 i 97,5 percentyl jako 95% przedział ufności.

**Porównuj w parach.** Oba modele są oceniane na tych samych zdjęciach, więc licz różnicę błędów na każdym zdjęciu: dᵢ = |eᵢ(CSRNet)| − |eᵢ(YOLO)|. Bootstrap średniej dᵢ daje przedział dla różnicy MAE. Jeśli przedział nie obejmuje zera, różnica jest istotna. To samo zrób w każdej grupie gęstości, bo to jest Twoje pytanie badawcze. Uzupełniająco możesz podać test Wilcoxona dla par \[36\].

**Uwaga na domeny.** Zdjęcia z jednej domeny są do siebie podobne, więc nie są niezależne. Prawdziwa liczba „niezależnych” obserwacji jest bliższa 18 domenom niż 1381 zdjęciom. Uczciwszy wariant to **bootstrap po domenach**: losujesz ze zwracaniem domeny, a z nimi wszystkie ich zdjęcia. Przedziały wyjdą szersze, i to jest prawdziwszy obraz niepewności.

```python
import numpy as np

# df: jeden wiersz na obraz testowy, kolumny: domain, y, pred_csr, pred_yolo
def paired_bootstrap(df, n_boot=10_000, by_domain=False, seed=0):
    rng = np.random.default_rng(seed)
    d = (df.pred_csr - df.y).abs() - (df.pred_yolo - df.y).abs()
    if by_domain:
        groups = [d[df.domain == g].to_numpy() for g in df.domain.unique()]
        stats = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
                 for _ in range(n_boot)]
    else:
        arr = d.to_numpy()
        stats = [rng.choice(arr, size=len(arr)).mean() for _ in range(n_boot)]
    return d.mean(), np.percentile(stats, [2.5, 97.5])
```

### Powtarzalność: co zapisać w pracy

Według listy kontrolnej NeurIPS (Pineau i in. \[24\]) i zaleceń Dodge'a i in. \[25\]:

- [ ] wersja danych i podziału, liczby kontrolne
- [ ] wszystkie hiperparametry i sposób ich wyboru (także te, których nie stroiłaś)
- [ ] ile treningów wykonałaś łącznie (11 dla CSRNet + YOLO), nie tylko te pokazane
- [ ] liczba ziaren i rozrzut dla każdego modelu
- [ ] sprzęt, czas treningu, wersje bibliotek (TODO w pracy)
- [ ] adres repozytorium i commit (TODO w pracy)
- [ ] sposób wyboru modelu, ustalony przed testem

## III.3 Krytyczna analiza Twojego projektu: co przemyśleć

Projekt jest metodycznie solidny jak na inżynierkę. Najważniejsze, co zostało, to **uczciwa interpretacja**: odwrócenie kolejności między walidacją a testem, rozbieżność z literaturą i warunki porównania z YOLO. Poniżej od najważniejszego.

### 1. Model wybrany na walidacji jest gorszy na teście (najważniejsze)

**Czego nie robić:** nie zmieniaj teraz „głównego” modelu CSRNet na `crop_only` dlatego, że wypadł lepiej na teście. To byłby wybór modelu na teście, czyli dokładnie ten błąd, przed którym chroniłaś się cały projekt \[22\].

**Co zrobić:**

- Jako główny wynik CSRNet podaj model wybrany według kryterium ustalonego **przed** testem. Wyniki drugiego modelu pokaż obok, z wyraźnym opisem, że to analiza po fakcie.
- Potraktuj odwrócenie jako **wynik**, nie jako porażkę: „na walidacji zdominowanej przez rzadkie łany z 11 domen augmentacja skali poprawiała wynik, ale na nowych domenach testowych pogorszyła go w KSU i Terraref, a poprawiła w UQ”. To ilustruje tezę Gulrajaniego i Lopez-Paza, że przy przesunięciu domen wybór modelu jest częścią metody \[20\].
- Zauważ, że `geom_scale` + cosinus to **dwie** zmiany względem `crop_only`. Jeśli masz na teście `geom_scale` bez cosinusa, możesz rozdzielić efekty. Jeśli nie, napisz, że efekt dotyczy kombinacji.
- Sprawdź, skąd bierze się pogorszenie w KSU: czy KSU ma kłosy większe od mediany? Augmentacja λ < 1 uczy model, że małe i gęste = dużo kłosów; jeśli KSU ma duże kłosy, model mógł się nauczyć inaczej je ważyć. Pomoże histogram rozmiaru ramek per domena.

### 2. Rozbieżność z literaturą

CSNet \[14\] podaje dla CSRNet MAE 5,88 na GWHD 2021, a Ty masz ok. 15. Trójkrotna różnica wymaga wyjaśnienia, bo recenzent może zapytać, czy Twój CSRNet jest dobrze wytrenowany. Sprawdzone 22.11 w artykule: (a) podział jest losowy, 80% trening, 10% walidacja, 10% test (5206/651/652 obrazów), a nie oficjalny z rozłącznymi domenami; (b) wszystkie obrazy przeskalowano do 512×512; (c) artykuł nie podaje, kto i jak (epoki, rozmiar wejścia) trenował CSRNet i YOLOv8. Ich test zawiera więc zdjęcia z pól znanych z treningu, a Twój wyłącznie z nowych. Duża część różnicy (5,88 vs ok. 15) wynika najpewniej z przesunięcia domen, co wzmacnia Twoją pracę. Ciekawe jest też, że u nich CSRNet wygrywa z YOLOv8 na znanych polach, a u Ciebie przegrywa z YOLO26 na nowych; Twoje YOLO26 na nowych polach (MAE ok. 9,1) wypada prawie tak, jak ich YOLOv8 na znanych (8,96). Nadal warto sprawdzić krzywe treningu, bo Twój trening (60 epok, η = 10⁻⁵, T4) mógł być niewystarczający, ale porównanie z CSNet nie jest na to dowodem. Do dyskusji: jedno zdanie, że wyniki nie są bezpośrednio porównywalne z powodu innego podziału i rozdzielczości.

### 3. Uczciwość porównania z YOLO

| Czynnik | YOLO26m | CSRNet | Co z tym zrobić |
| --- | --- | --- | --- |
| Pretrening | COCO, to samo zadanie (detekcja) | ImageNet, inne zadanie (klasyfikacja) | opisać jako część „praktycznego” porównania |
| Kalibracja wyniku | próg pewności strojony na walidacji pod MAE | brak | rozważyć kalibrację liniową CSRNet na walidacji (punkt 4) |
| Ziarna | 1 | 3 | dopuścić 2 ziarna YOLO |
| Architektura | 2026 | 2018 | nazwać wprost w ograniczeniach |
| Parametry, czas, pamięć | ? | ? | dodać tabelę kosztu: parametry, czas treningu, czas inferencji na obraz |
| NMS | domyślnie tak (one-to-many) | nie dotyczy | sprawdzić tryb i próg IoU, opisać |

Najważniejsze: próg pewności YOLO to **kalibracja liczby** na walidacji. CSRNet nie dostał żadnego odpowiednika. To przewaga YOLO, którą da się wyrównać jednym parametrem.

### 4. Systematyczne zaniżanie przy dużej gęstości

Wszystkie modele zaniżają przy >54 kłosach, a |bias| ≈ MAE. Trzy hipotezy, które możesz sprawdzić bez GPU:

1. **Etykiety:** w gęstych domenach anotatorzy mogli oznaczać kłosy częściowo widoczne, których żaden model nie widzi. Obejrzyj 10 najgorszych zdjęć z nałożonymi ramkami.
2. **Skala:** porównaj rozmiar ramek w domenach testowych z treningowymi.
3. **Regresja do średniej** (I.5): jeśli zaniżanie rośnie liniowo z liczbą, kalibracja y = a·ŷ + b dopasowana **na walidacji** częściowo je usunie. Uwaga: walidacja ma tylko 54 zdjęcia >54, więc kalibracja będzie niepewna. Opisz to.

### 5. Pojedyncze katastrofy (Terraref)

RMSE dużo większe od MAE w Terraref oznacza kilka zdjęć z ogromnym błędem. Obejrzyj je. Częste przyczyny: zdjęcia prawie bez kłosów, gdzie CSRNet stawia gęstość na liściach albo glebie; nietypowe oświetlenie; znany duplikat w Terraref\_2. Takie obrazy są świetnym materiałem na rysunek „gdzie metoda zawodzi”.

### 6. Hipoteza nie potwierdziła się i to jest OK

Hipoteza robocza mówiła, że mapy gęstości zyskują przewagę przy dużym zagęszczeniu. W zakresie GWHD (do ok. 180 kłosów, kłosy ok. 70 px) dane jej nie wspierają. To pełnoprawny wynik pracy inżynierskiej, jeśli: (a) sformułujesz go precyzyjnie („w badanym zakresie i dla tych implementacji”), (b) wyjaśnisz możliwe przyczyny (I.6), (c) wskażesz, gdzie przewaga mogłaby się ujawnić (np. zdjęcia z drona z wyższej wysokości, gdzie kłosy mają kilka pikseli). Ostatni punkt łączy się z motywacją BSP z Twojego wstępu.

### 7. Ograniczenia do rozdziału „Dyskusja”

- jedno σ, brak analizy wrażliwości;
- walidacja niezbalansowana względem gęstości i z innymi domenami niż test;
- `geom_scale` zaprojektowany po obejrzeniu wyników walidacji (już opisane);
- jedno ziarno YOLO;
- różnice w pretreningu i wieku architektur;
- grupy liczone po liczbie kłosów, a nie po fizycznej gęstości (kłosy/m²), bo GWHD nie podaje skali w metrach.

## III.4 Co spróbować: lista z priorytetami

Najwięcej wartości dają teraz analizy na plikach CSV, które już masz: nie wymagają GPU ani czekania na PLGrid. Nowe treningi są dopiero na drugim miejscu.

### Bez GPU (zrób najpierw, każde to godzina–dwie)

- [ ] **Trywialny baseline:** MAE i RMSE na teście przy przewidywaniu średniej liczby kłosów z treningu (III.1).
- [ ] **Paired bootstrap** CSRNet vs YOLO: całość i każda grupa gęstości, wariant po zdjęciach i po domenach (III.2).
- [ ] **Błąd względny** (rMAE) w grupach i **wykres Blanda–Altmana** albo rozrzutu z obiema metodami (I.7).
- [ ] **Galeria błędów:** 5–10 najgorszych zdjęć dla każdej metody, z ramkami GT, detekcjami YOLO i mapą CSRNet (III.3 pkt 4–5).
- [ ] **Ujemna masa:** ile ujemnej sumy produkuje CSRNet na teście (II.5).
- [ ] **Tryb NMS w YOLO26:** sprawdź i opisz (I.6).
- [ ] **Protokół CSNet:** sprawdź podział testowy u Li i in. 2024 (III.3 pkt 2).
- [ ] **Tabela kosztu:** liczba parametrów, czas treningu, czas inferencji na obraz dla obu metod.
- [ ] **Rozmiar kłosów per domena:** histogram wymiarów ramek w KSU, UQ, Terraref vs trening.
- [ ] **Kalibracja liniowa CSRNet** dopasowana na walidacji, podana jako analiza dodatkowa (III.3 pkt 3–4).
- [ ] Ujednolicić liczbę obrazów testowych (1381 czy 1382).

### Z GPU (jeśli będzie czas)

- [ ] **2 dodatkowe ziarna YOLO** dla obu wariantów: bez tego nie można nic powiedzieć o efekcie augmentacji u YOLO.
- [ ] Opcjonalnie: CSRNet ze stratą Bayesian Loss albo DM-Count zamiast MSE (jedna zmiana naraz, publiczny kod) (I.5).
- [ ] Opcjonalnie: wrażliwość na σ (np. 6 i 15) na walidacji.

### Czego nie robić

- Nie zmieniać modelu głównego po obejrzeniu testu.
- Nie dzielić danych na nowo ani nie przenosić domen testowych do walidacji.
- Nie dokładać nowych architektur na ostatnie tygodnie. Lepsza głębsza analiza tego, co masz, niż płytka analiza większej liczby modeli.

### Jak to opisać w pracy

Każda analiza z listy to jeden akapit plus tabela albo rysunek w rozdziale „Wyniki” lub „Dyskusja”. Kolejność w rozdziale wyników: (1) wynik główny z przedziałami ufności i baseline'em, (2) błąd według gęstości, (3) domeny, (4) galeria błędów, (5) analizy dodatkowe. W dyskusji: odpowiedź na hipotezę, odwrócenie walidacja–test, rozbieżność z literaturą, ograniczenia.

## III.5 Plan nauki: co przeczytać i w jakiej kolejności

Osiem lektur w kolejności, w której się nawzajem tłumaczą. Przy każdej: na co zwrócić uwagę. Nie trzeba czytać całości; wystarczą wskazane fragmenty.

1. **Lempitsky i Zisserman 2010 \[1\]**, wstęp i sekcja 2. Definicja mapy gęstości i odległość MESA. Po lekturze powinnaś umieć narysować mapę dla 3 punktów i wyjaśnić, czemu suma = liczba.
2. **Zhang i in. 2016, MCNN \[2\]**, sekcja o generowaniu map (jądro adaptacyjne). Zrozum, dlaczego to jądro zakłada perspektywę.
3. **Li i in. 2018, CSRNet \[3\]**, całość (krótka). Szczególnie: dlaczego jedna kolumna zamiast wielu, konfiguracje A–D splotów rozszerzonych, jak generowano mapy dla różnych zbiorów. To Twój model, więc musisz znać go najlepiej.
4. **David i in. 2021, GWHD 2021 \[13\]**. Jak powstały domeny, jak zrobiono podział, jakie były problemy z etykietami.
5. **Wang i in. 2020, DM-Count \[7\]**, wstęp i sekcja o tym, dlaczego Gauss szkodzi. Daje język do krytyki własnej metody.
6. **Gulrajani i Lopez-Paz 2021 \[20\]**, sekcja o wyborze modelu. Bezpośrednio tłumaczy Twoje odwrócenie walidacja–test.
7. **Kapoor i Narayanan 2023 \[21\]**, taksonomia przecieków danych. Dobra do sekcji o metodyce i na obronę.
8. **Bouthillier i in. 2021 \[23\]**, wnioski. Dlaczego ziarna i przedziały ufności są obowiązkowe.

Dodatkowo, praktycznie: wpis Andreja Karpathy'ego „A Recipe for Training Neural Networks” \[28\] (blog, nie artykuł naukowy, ale najlepszy krótki tekst o warsztacie treningu sieci) i przegląd Gao i in. \[10\], jeśli chcesz zobaczyć całe pole liczenia tłumów na jednej mapie.

### Jak sprawdzić, że umiesz to obronić

Spróbuj bez notatek, na głos, w 2 minuty na pytanie:

- [ ] Czym jest mapa gęstości i dlaczego jej suma to liczba obiektów?
- [ ] Dlaczego CSRNet, a nie nowszy model? Co ma każda jego część?
- [ ] Jak wybrałaś σ i czego nie zbadałaś?
- [ ] Dlaczego augmentacja skali pomogła na walidacji, a zaszkodziła w części domen testowych?
- [ ] Dlaczego YOLO wygrało i co to mówi o Twojej hipotezie?
- [ ] Skąd wiesz, że różnice nie są przypadkowe?
- [ ] Jak zapobiegłaś przeciekowi danych i strojeniu na teście?
- [ ] Czym Twoje wyniki różnią się od literatury i dlaczego?

## Bibliografia

Pozycje oznaczone ★ są w planie nauki (III.5). Linki prowadzą do wersji otwartych (arXiv, PMC) albo DOI.

1. ★ Lempitsky V., Zisserman A. (2010). Learning to count objects in images. NIPS 23, 1324–1332.
2. ★ Zhang Y., Zhou D., Chen S., Gao S., Ma Y. (2016). Single-image crowd counting via multi-column CNN. CVPR, 589–597.
3. ★ Li Y., Zhang X., Chen D. (2018). CSRNet: Dilated convolutional neural networks for understanding the highly congested scenes. CVPR, 1091–1100. [arXiv:1802.10062](https://arxiv.org/abs/1802.10062)
4. Yu F., Koltun V. (2016). Multi-scale context aggregation by dilated convolutions. ICLR. [arXiv:1511.07122](https://arxiv.org/abs/1511.07122)
5. Simonyan K., Zisserman A. (2015). Very deep convolutional networks for large-scale image recognition. ICLR. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
6. Ma Z., Wei X., Hong X., Gong Y. (2019). Bayesian loss for crowd count estimation with point supervision. ICCV. [arXiv:1908.03684](https://arxiv.org/abs/1908.03684)
7. ★ Wang B., Liu H., Samaras D., Hoai M. (2020). Distribution matching for crowd counting. NeurIPS 33. [arXiv:2009.13077](https://arxiv.org/abs/2009.13077)
8. Song Q. i in. (2021). Rethinking counting and localization in crowds: A purely point-based framework. ICCV. [arXiv:2107.12746](https://arxiv.org/abs/2107.12746)
9. Wan J., Chan A. B. (2019). Adaptive density map generation for crowd counting. ICCV.
10. Gao G., Gao J., Liu Q., Wang Q., Wang Y. (2020). CNN-based density estimation and crowd counting: A survey. [arXiv:2003.12783](https://arxiv.org/abs/2003.12783)
11. Lu H., Cao Z., Xiao Y., Zhuang B., Shen C. (2017). TasselNet: counting maize tassels in the wild via local counts regression network. Plant Methods 13, 79. [doi:10.1186/s13007-017-0224-0](https://doi.org/10.1186/s13007-017-0224-0)
12. Madec S. i in. (2019). Ear density estimation from high resolution RGB imagery using deep learning technique. Agricultural and Forest Meteorology 264, 225–234. [doi:10.1016/j.agrformet.2018.10.013](https://doi.org/10.1016/j.agrformet.2018.10.013)
13. ★ David E. i in. (2021). Global Wheat Head Detection 2021: An improved dataset for benchmarking wheat head detection methods. Plant Phenomics 2021, 9846158. [PMC8548052](https://pmc.ncbi.nlm.nih.gov/articles/PMC8548052); dane: [Zenodo 5092309](https://zenodo.org/record/5092309)
14. Li Y. i in. (2024). CSNet: A count-supervised network via multiscale MLP-Mixer for wheat ear counting. Plant Phenomics 6, 0236. [doi:10.34133/plantphenomics.0236](https://doi.org/10.34133/plantphenomics.0236)
15. Guo H. (2023). Wheat head counting by estimating a density map with convolutional neural networks. [arXiv:2303.10542](https://arxiv.org/abs/2303.10542)
16. Zhang G. i in. (2024). A density map-based method for counting wheat ears. Frontiers in Plant Science 15, 1354428. [doi:10.3389/fpls.2024.1354428](https://doi.org/10.3389/fpls.2024.1354428)
17. Goldman E. i in. (2019). Precise detection in densely packed scenes. CVPR. [arXiv:1904.00853](https://arxiv.org/abs/1904.00853)
18. Bodla N., Singh B., Chellappa R., Davis L. S. (2017). Soft-NMS: Improving object detection with one line of code. ICCV. [arXiv:1704.04503](https://arxiv.org/abs/1704.04503)
19. Jocher G. i in. (2026). Ultralytics YOLO26: Unified real-time end-to-end vision models. [arXiv:2606.03748](https://arxiv.org/abs/2606.03748); tryby z NMS i bez: [dokumentacja Ultralytics](https://docs.ultralytics.com/guides/end2end-detection)
20. ★ Gulrajani I., Lopez-Paz D. (2021). In search of lost domain generalization. ICLR. [arXiv:2007.01434](https://arxiv.org/abs/2007.01434)
21. ★ Kapoor S., Narayanan A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4(9), 100804. [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
22. Cawley G. C., Talbot N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. JMLR 11, 2079–2107.
23. ★ Bouthillier X. i in. (2021). Accounting for variance in machine learning benchmarks. MLSys. [arXiv:2103.03098](https://arxiv.org/abs/2103.03098)
24. Pineau J. i in. (2021). Improving reproducibility in machine learning research. JMLR 22(164), 1–20.
25. Dodge J. i in. (2019). Show your work: Improved reporting of experimental results. EMNLP. [arXiv:1909.03004](https://arxiv.org/abs/1909.03004)
26. Efron B., Tibshirani R. (1993). An Introduction to the Bootstrap. Chapman & Hall.
27. Bland J. M., Altman D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. The Lancet 327(8476), 307–310.
28. Karpathy A. (2019). A recipe for training neural networks (wpis na blogu). [karpathy.github.io](https://karpathy.github.io/2019/04/25/recipe/)
29. Lipton Z. C., Steinhardt J. (2019). Troubling trends in machine learning scholarship. ACM Queue 17(1). [arXiv:1807.03341](https://arxiv.org/abs/1807.03341)
30. Idrees H. i in. (2018). Composition loss for counting, density map estimation and localization in dense crowds. ECCV. (dodatkowa)
31. Luo W., Li Y., Urtasun R., Zemel R. (2016). Understanding the effective receptive field in deep convolutional neural networks. NIPS 29. [arXiv:1701.04128](https://arxiv.org/abs/1701.04128)
32. Loshchilov I., Hutter F. (2017). SGDR: Stochastic gradient descent with warm restarts. ICLR. [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)
33. Kingma D. P., Ba J. (2015). Adam: A method for stochastic optimization. ICLR. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
34. Recht B., Roelofs R., Schmidt L., Shankar V. (2019). Do ImageNet classifiers generalize to ImageNet? ICML. (dodatkowa: jak bardzo wynik zależy od konkretnego zbioru testowego)
35. Sam D. B. i in. (2021). Locate, size, and count: Accurately resolving people in dense crowds via detection. IEEE TPAMI 43(8). [arXiv:1906.07538](https://arxiv.org/abs/1906.07538)
36. Dror R., Baumer G., Shlomov S., Reichart R. (2018). The hitchhiker's guide to testing statistical significance in natural language processing. ACL.
37. Wan J., Liu Z., Chan A. B. (2021). A generalized loss function for crowd counting and localization. CVPR. (dodatkowa)
38. Liu W., Salzmann M., Fua P. (2019). Context-aware crowd counting. CVPR. [arXiv:1811.10452](https://arxiv.org/abs/1811.10452)
39. Sadeghi-Tehran P. i in. (2019). DeepCount: In-field automatic quantification of wheat spikes using simple linear iterative clustering and deep convolutional neural networks. Frontiers in Plant Science 10, 1176. [doi:10.3389/fpls.2019.01176](https://doi.org/10.3389/fpls.2019.01176)
40. Shorten C., Khoshgoftaar T. M. (2019). A survey on image data augmentation for deep learning. Journal of Big Data 6, 60. [doi:10.1186/s40537-019-0197-0](https://doi.org/10.1186/s40537-019-0197-0)
41. Guerrero-Gómez-Olmedo R. i in. (2015). Extremely overlapping vehicle counting. IbPRIA (zbiór TRANCOS i miara GAME).

Opisy Twojego kodu i wyników (część II) pochodzą z naszych rozmów z 9–19.11.2026 i z rozdziałów pracy, które wtedy powstawały. Szczegóły bibliograficzne pozycji bez linku (np. strony) warto potwierdzić przed wpisaniem do pracy.
