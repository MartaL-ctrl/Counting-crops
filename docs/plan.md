# Plan do konferencji i do oddania pracy (23.11–1.01)

Nov 22, 2026 · @Mery

## Założenia i kamienie milowe

Plan ma 40 dni i trzy fazy: **analizy** (do 29.11), **referat** (do 7.12) i **pisanie pracy własnymi słowami** (do 31.12). Analizy z pierwszego tygodnia są wspólne: każda trafia i na slajd, i do rozdziałów „Wyniki” oraz „Dyskusja”.

| Data      | Kamień milowy                                                               |
| --------- | --------------------------------------------------------------------------- |
| pt 27.11  | dostęp do PLGrid (założenie; jeśli się przesunie, patrz „Ryzyka i plan B”)  |
| ndz 29.11 | wszystkie analizy bez GPU gotowe, wyniki w jednym pliku                     |
| śr 2.12   | pierwsza wersja slajdów                                                     |
| pon 7.12  | konferencja, referat 12 minut                                               |
| ndz 13.12 | rozdział „Wyniki” napisany samodzielnie, ostatni dzień na nowe eksperymenty |
| ndz 20.12 | „Dyskusja”, „Metoda” i „Dane” napisane samodzielnie; wysyłka do promotora   |
| śr 30.12  | pełna wersja przeczytana od początku do końca                               |
| czw 31.12 | oddanie (termin: 1.01)                                                      |

**Założenia:**

- Pracujesz ok. 3–5 h dziennie w dni robocze i mniej w weekendy. Każdy dzień ma 2–4 zadania; jeśli coś się przeciągnie, przesuwasz je na dzień buforowy, a nie kosztem snu.
- „Przyszły piątek” przyjąłem jako 27.11. Do tego dnia trenujesz tylko w Colabie.
- **Promotor odpisuje wolno**, więc tekst wysyłasz mu partiami: „Wyniki” ok. 13.12, resztę ok. 20.12. Wtedy ma czas na uwagi przed oddaniem.
- 24–26.12 to święta: w planie są luźne, ale można je wykorzystać jako bufor.
- Każdy punkt ma trzy dopiski: **Jak** (krótko, co zrobić), **Dokumentuj** (co zapisać, żeby potem napisać o tym w pracy) i **Pojęcia** (co musisz rozumieć; numery sekcji odsyłają do [notatek](https://claude.ai/artifact/RmudfuLo2c8NrAsi2YAEed)).

## Oś czasu

&#91;embedded content: plan 23.11–31.12 · 5 faz, 5 kamieni milowych\]

Przed konferencją liczysz i przygotowujesz referat, po niej piszesz. Eksperymenty kończą się 13.12, żeby ostatnie dwa tygodnie były tylko na tekst.

## Zasady na cały okres

Pięć nawyków, które oszczędzą Ci najwięcej czasu przy pisaniu. Ustaw je w poniedziałek 23.11 i trzymaj się ich do końca.

### 1. Dziennik projektu (5 minut dziennie)

Jeden plik `docs/dziennik.md` w repozytorium. Na koniec każdego dnia pracy dopisujesz wpis:

```markdown
## 2026-11-24 (wt)

- Zrobione: wykres błędu względem liczby kłosów, rMAE w 8 przedziałach
- Wynik: błąd względny CSRNet rośnie od ok. X kłosów, YOLO stabilny
- Pliki: analysis/01_bledy_vs_liczba.ipynb, figures/blad_vs_liczba.pdf (commit abc123)
- Decyzje i dlaczego: przedziały co 20 kłosów, bo w grupie >54 jest za mało zdjęć na drobniejsze
- Problemy / pytania: czy grupować po prawdziwej liczbie? -> tak (I.7)
- Czas: ok. 3 h
```

Z tego pliku napiszesz rozdział wyników (decyzje i ich uzasadnienia), a przy okazji masz gotowy materiał do raportu o nawyku, którego nie trackowałaś.

### 2. Jedno miejsce na analizy

- `analysis/` – notebooki z numerem i nazwą: `01_baseline.ipynb`, `02_bledy_vs_liczba.ipynb`… Każdy czyta tylko pliki CSV z predykcjami i zapisuje wyniki, nie trenuje.
- `results/analysis/` – tabele (CSV) wygenerowane przez notebooki.
- `figures/` – rysunki w PDF (do pracy) i PNG (do slajdów), z tego samego kodu.
- Liczby w pracy i na slajdach przepisujesz **tylko** z wygenerowanych tabel, nigdy z pamięci. Dwa razy już znalazłaś rozjazdy w liczbach (np. 1381 i 1382 obrazów testowych).

### 3. Reguła testu

Każdy nowy model (nowe ziarna, nowe warianty) wybierasz na walidacji, według reguły zapisanej w dzienniku **przed** treningiem. Test uruchamiasz raz dla modelu już wybranego. Analizy z tygodnia 1 dotyczą modeli, które już przeszły ocenę testową, więc analiza ich błędów na teście jest w porządku. Nie możesz tylko na tej podstawie zmieniać wyboru modelu.

### 4. Pisanie własnymi słowami

Metoda dla każdego rozdziału, który dziś napisało AI:

1. Przeczytaj obecną wersję i notatki z dziennika. Wypisz na kartce 5–10 punktów, które rozdział ma przekazać.
2. **Zamknij stary tekst.** Napisz rozdział od nowa z samych punktów, własnym językiem. Niech będzie gorzej sformułowany; szlif przyjdzie później.
3. Dopiero teraz porównaj ze starą wersją: czy nie zgubiłaś faktu, liczby, cytowania. Przenieś brakujące **fakty**, nie zdania.
4. Przeczytaj na głos. Co brzmi nie jak Ty, przepisz.

Zapytaj promotora albo sprawdź w regulaminie dyplomowania wydziału, czy i jak trzeba zadeklarować użycie narzędzi AI. Lepiej wiedzieć to teraz niż 30.12.

### 5. Kopie i wersje

- Commit codziennie, z opisem. Tag `konferencja` przed 7.12 i `oddanie` przed 31.12; ten drugi hash wpisujesz w pracę.
- Overleaf: przed każdym dużym przepisaniem rozdziału pobierz ZIP albo użyj historii wersji.
- Checkpointy modeli i CSV z predykcjami trzymaj w dwóch miejscach (Dysk Google i PLGrid albo dysk lokalny).

### 6. Kto co robi: Ty i czat

Przy każdym punkcie są trzy dopiski: **Ty** (co robisz sama), **Czat** (w czym mogę pomóc) i **Sprawdź się** (pytania, na które powinnaś umieć odpowiedzieć po zrobieniu punktu; jeśli nie umiesz, zapytaj czat albo wróć do notatek).

Ogólna zasada podziału:

- **Ty** uruchamiasz kod (Colab, PLGrid), podejmujesz decyzje, patrzysz na obrazki, piszesz pracę i występujesz. Nikt nie zrobi za Ciebie zrozumienia wyniku.
- **Czat** może: napisać albo poprawić kod notebooka czy skryptu (gdy wyślesz CSV, fragment kodu albo ZIP repozytorium), policzyć statystyki i narysować wykresy z plików, które załączysz, wyjaśnić wynik, sprawdzić Twój tekst (merytorycznie i językowo, bez pisania go za Ciebie), ułożyć slajdy z Twoich rysunków, zadać Ci pytania jak recenzent.
- **Czat nie może:** uruchomić niczego w Twoim Colabie ani na PLGrid, zobaczyć Twoich plików, jeśli ich nie wyślesz, ani zapamiętać wyników z poprzednich dni, jeśli nie ma ich w dzienniku albo w rozmowie.
- **Jak przekazywać:** wysyłaj pliki CSV z predykcjami, logi treningów, wynik komendy albo zrzut ekranu z błędem, a przy każdej nowej rozmowie fragment dziennika. Wtedy czat wie, na czym stoisz.

## Tydzień 1 (23–29.11): analizy bez GPU, start PLGrid

Cel tygodnia: wszystkie pięć obietnic ze streszczenia referatu policzone na modelach, które już masz. Na koniec tygodnia masz plik z wynikami i rysunkami, z którego powstaną i slajdy, i rozdział „Wyniki”.

**Aktualizacja 27.11 (pt wieczór):** wt–czw wypadły, ale jest PLGrid i są wyniki treningu 120 epok. Tydzień jest przebudowany: dziś wieczorem start PLGrid i zadania na noc, w sobotę duży dzień (bloki A–E, wszystkie analizy z wt–czw), niedziela bez zmian plus kilka nowych punktów. Doszyły też wnioski z odpowiedzi promotora: główne porównanie praktyczne, kara za liczbę w stracie, porównanie wersji YOLO pod kątem małych obiektów, rozkład danych w treningu.

### pon 23.11: porządek i pierwsze liczby

- [x] Załóż dziennik i foldery `analysis/`, `results/analysis/`, `figures/`
    - Jak: według sekcji „Zasady”; pierwszy wpis w dzienniku to stan projektu dziś (co wytrenowane, gdzie leżą pliki).
    - Dokumentuj: lista modeli z nazwą, ziarnem, commitem i ścieżką do checkpointu i CSV.
- [x] Mail do promotora
    - Jak: krótko: zgłoszony referat na Barbórkową (tytuł), przyjdzie prośba o zatwierdzenie; pytanie, czy i jak deklarować użycie AI w pracy; plan wysłania mu „Wyników” ok. 13.12 i reszty ok. 20.12.
    - Dokumentuj: data wysłania, odpowiedź.
- [x] Zbierz pliki predykcji w jedno miejsce i sprawdź ich spójność
    - Jak: CSV testowe i walidacyjne dla CSRNet `crop_only` (3 ziarna), `geom_scale` + cosinus (3 ziarna), YOLO `default` i `geom`. Sprawdź liczbę wierszy (1381 czy 1382?) i to, że wszystkie pliki mają te same identyfikatory obrazów w tej samej kolejności.
    - Dokumentuj: ostateczna liczba obrazów testowych i skąd brała się rozbieżność.
- [x] Trywialny baseline
    - Jak: średnia liczba kłosów na obrazach treningowych jako predykcja dla każdego obrazu testowego; MAE, RMSE, bias, osobno w grupach ≤34 / 35–54 / >54.
    - Dokumentuj: tabela `results/analysis/baseline.csv`; jedno zdanie: o ile procent każdy model jest lepszy od baseline'u.
    - Pojęcia: baseline, MAE, RMSE, bias (I.7, III.1).
- [x] Sprawdź, jak YOLO liczyło detekcje
    - Jak: w kodzie predykcji znajdź, czy używasz domyślnego trybu (głowica one-to-many + NMS) czy `nms=False`; zapisz próg IoU, rozmiar obrazu (`imgsz`) i wybrany próg pewności.
    - Dokumentuj: te cztery wartości w dzienniku; trafią do rozdziału „Metoda”.
    - Pojęcia: NMS, IoU, próg pewności, głowica one-to-one (I.6).
- [x] Jeśli trening YOLO mieści się w sesji Colaba: uruchom drugie ziarno YOLO `geom`
    - Jak: ta sama konfiguracja, inne ziarno; zapisz wynik walidacyjny i wybrany próg. Testu jeszcze nie uruchamiaj (zrobisz to dla wszystkich ziaren naraz).
    - Dokumentuj: konfiguracja, ziarno, sprzęt, czas.
    - **Ty:** uruchamiasz trening w Colabie i pilnujesz sesji.
    - **Czat:** pomoże zmienić ziarno w konfiguracji i odczytać logi, jeśli coś się wysypie.
    - **Sprawdź się:** dlaczego testu nie uruchamiasz od razu po treningu tego ziarna?
- [x] Sprawdź krzywe treningu CSRNet: czy model był niedotrenowany
    - Jak: wykres MAE walidacyjnego (co 2 epoki) dla `crop_only` i `geom_scale` + cosinus, wszystkie ziarna. Jeśli w 60. epoce błąd nadal wyraźnie spadał, model był trenowany za krótko i warto dać mu więcej epok na PLGrid. Jeśli się wypłaszczył, więcej epok niewiele da, a lepiej spróbować większego wycinka.
    - Dokumentuj: wykres + jedno zdanie wniosku; od tego zależy, który „poprawiony” wariant uruchomisz w piątek.
    - Pojęcia: niedotrenowanie vs przeuczenie, krzywa uczenia, nasycenie błędu walidacyjnego.
    - **Ty:** znajdujesz pliki z historii treningu (CSV albo logi) i oceniasz kształt krzywej.
    - **Czat:** narysuje krzywe z wysłanych logów i pomoże je zinterpretować.
    - **Sprawdź się:** jak na krzywej wygląda niedotrenowanie, a jak przeuczenie? Dlaczego krzywa walidacyjna skacze bardziej niż treningowa?
- [x] Sprawdź konfigurację YOLO `geom`: czy augmentacje są wyrównane z CSRNet
    - Jak: w pliku z hiperparametrami treningu YOLO sprawdź: mozaika (`mosaic`), mixup, kopiuj-wklej, zmiany kolorów (`hsv_h`, `hsv_s`, `hsv_v`) – powinny być wyłączone; skala (`scale`) ok. 0,4, czyli zakres 0,6–1,4 jak w `geom_scale`; odbicia (`fliplr`, `flipud`) włączone. Jeśli tak, masz już **porównanie wyrównane**: YOLO `geom` vs CSRNet `geom_scale`.
    - Dokumentuj: tabela augmentacji obok siebie (CSRNet `geom_scale` | YOLO `geom` | YOLO `default`), z różnicami, których nie da się wyrównać (np. obrót o 90° vs odbicie pionowe). Trafi do rozdziału „Metoda”.
    - Pojęcia: porównanie praktyczne vs wyrównane (III.3 pkt 3), augmentacje wbudowane w Ultralytics.
    - **Ty:** otwierasz konfigurację obu wariantów YOLO i wypisujesz wartości.
    - **Czat:** porówna je z augmentacjami CSRNet i powie, czego nie da się wyrównać.
    - **Sprawdź się:** czym różni się porównanie praktyczne od wyrównanego i na jakie pytanie odpowiada każde?

### pt 27.11 wieczór (dziś, ok. 1,5–2 h): PLGrid

- [x] Szybki rzut oka na trening 120 epok (15 min, pełna analiza jutro w bloku A)
    - Jak: sprawdź tylko, czy trening się skończył, czy są zapisane checkpointy (najlepszy i ostatni), historia walidacji i konfiguracja. Skopiuj je w bezpieczne miejsce. **Nie** uruchamiaj testu.
    - **Ty:** sprawdzasz pliki. **Czat:** nic, to 15 minut porządku.
- [x] Kolejność na dziś: logowanie i środowisko → zadanie testowe → integracja → ziarna YOLO26 jako zadania na noc. Kod CSRNet zmieniasz dopiero jutro, dziś uruchamiasz tylko to, co nie wymaga zmian w kodzie.
- [ ] Pierwsze logowanie i środowisko
    - Jak: SSH na klaster, sprawdź nazwę grantu i partycji GPU, załóż środowisko (conda/venv) z tymi samymi wersjami bibliotek co w Colabie, skopiuj dane i kod.
    - Dokumentuj: nazwa klastra, grantu, wersje bibliotek, typ GPU. Do pracy potrzebne jest też podziękowanie dla PLGrid (sprawdź wymaganą formułę na stronie PLGrid).
    - Pojęcia: SSH, SLURM, zadanie wsadowe, partycja, grant obliczeniowy.
    - **Ty:** logujesz się i stawiasz środowisko.
    - **Czat:** napisze skrypt SLURM i pomoże przy błędach (wklej komunikat).
    - **Sprawdź się:** czym różni się węzeł logowania od węzła obliczeniowego? Dlaczego nie trenujesz na węźle logowania?
- [ ] Zadanie testowe
    - Jak: krótki trening (np. 1 epoka na kilku obrazach) jako zadanie SLURM; sprawdź, czy logi i checkpoint zapisują się tam, gdzie trzeba.
    - **Ty:** wysyłasz zadanie i sprawdzasz jego wynik.
    - **Czat:** pomoże odczytać logi SLURM.
    - **Sprawdź się:** jak sprawdzisz status zadania i gdzie szukać jego wyjścia?
- [ ] Integracja potoku z PLGrid
    - Jak: (1) dane GWHD w katalogu grupy albo w scratchu (nie w katalogu domowym, który ma mały limit), ścieżki tylko w pliku YAML, nie w kodzie; (2) jeden uniwersalny skrypt SLURM, który przyjmuje plik konfiguracyjny (`sbatch train.sh configs/xxx.yaml`), z nazwą zadania i plikiem logów zawierającym nazwę konfiguracji; (3) wyniki każdego przebiegu w osobnym katalogu `outputs/<nazwa>_<ziarno>`; (4) sposób ściągania CSV i logów na laptopa (`scp`/`rsync`) do notebooków analizy; (5) commit kodu przed każdym zadaniem, hash zapisany w logu.
    - Dokumentuj: typ GPU, wersje bibliotek (`pip freeze > env_plgrid.txt`), ścieżki, przykładowe polecenie uruchomienia.
    - **Ty:** konfigurujesz środowisko i uruchamiasz.
    - **Czat:** napisze skrypt SLURM, skrypt ściągania wyników i pomoże przy błędach (wklej komunikat i wynik `sinfo`/`squeue`).
    - **Sprawdź się:** dlaczego ścieżki trzymasz w YAML, a nie w kodzie? Jak sprawdzisz, który commit wyprodukował dany wynik?
- [ ] Uruchom brakujące ziarna YOLO
    - Jak: łącznie 3 ziarna na wariant (`default` i `geom`); te same ustawienia co pierwsze ziarno. Próg pewności dla każdego ziarna z jego walidacji.
    - Dokumentuj: reguła wyboru (zapisana przed startem), identyfikatory zadań, sprzęt. Inny GPU niż w Colabie to drobna różnica, którą odnotowujesz.
    - **Ty:** zapisujesz regułę wyboru w dzienniku i uruchamiasz zadania.
    - **Czat:** pomoże ułożyć skrypt uruchamiający kilka ziaren naraz.
    - **Sprawdź się:** po co 3 ziarna? Co zrobisz, jeśli rozrzut między ziarnami będzie większy niż różnica między `default` i `geom`?
- [ ] Poprawiony CSRNet: 120 epok już wytrenowane (Colab); analiza i decyzja w sob. bloku A, ewentualne dodatkowe ziarna na PLGrid
    - Jak: wariant wybierz na podstawie krzywych z poniedziałku: dłuższy trening (np. 120 epok), większy wycinek (384–512) albo większa paczka (PLGrid ma więcej pamięci GPU niż T4). Najlepiej jedna zmiana względem obecnego najlepszego modelu, żeby wiedzieć, co pomogło.
    - Dokumentuj **przed** startem: co jest jedyną zmianą, hipoteza, reguła wyboru (MAE na walidacji, ta sama co wcześniej), liczba ziaren. Wybór tylko na walidacji: wyniki testowe już widziałaś, więc test uruchamiasz raz, dla już wybranego modelu.
    - Pojęcia: reguła wyboru modelu, przeciek przez test (III.1, III.3).
    - **Ty:** wybierasz wariant na podstawie krzywych i zapisujesz hipotezę przed startem.
    - **Czat:** pomoże zmienić konfigurację i oszacować czas oraz pamięć.
    - **Sprawdź się:** dlaczego najlepiej zmienić tylko jedną rzecz? Dlaczego tego modelu nie wolno wybrać na podstawie testu?
- [ ] Uruchom inne wersje YOLO (YOLOv8m, YOLO11m): która najlepiej radzi sobie z dużą liczbą małych obiektów (sugestia promotora); start w sobotę
    - Jak: YOLO26 to model z 2026 r., a CSRNet z 2018 r. Żeby sprawdzić, czy przewaga detekcji nie wynika tylko z nowszej architektury, dodaj: (1) **YOLOv8m** (2023, Ultralytics): ta sama biblioteka i ten sam kod, zmieniasz tylko plik wag; YOLOv8 występuje też w tabeli porównań CSNet. (2) **YOLO11m (2024, ta sama biblioteka). Promotor zasugerował najnowsze wersje i sprawdzenie, która najlepiej radzi sobie z małymi obiektami; YOLO26 ma do tego mechanizm STAL (przydział etykiet uwzględniający małe obiekty), co jest argumentem za nim w rozdziale „Metoda”. Faster R-CNN tylko jeśli zostanie dużo czasu GPU**. Te same dane, augmentacje `default` i `geom`, próg pewności z walidacji. Na start po jednym ziarnie.
    - Dokumentuj: rok publikacji i liczba parametrów każdego modelu; reguła wyboru przed startem. W wynikach: porównanie wersji YOLO (v8 → 11 → 26) obok CSRNet, ze szczególnym uwzględnieniem błędu w grupie >54 kłosów.
    - Pojęcia: detektor jednoetapowy vs dwuetapowy, generacje YOLO, anchor-based vs anchor-free.
    - **Ty:** uruchamiasz treningi, pilnujesz tych samych ustawień danych.
    - **Czat:** pomoże przygotować Faster R-CNN w torchvision (to inny kod niż Ultralytics) i liczenie z progiem.
    - **Sprawdź się:** czym różni się detektor jednoetapowy od dwuetapowego? Jaki wniosek wyciągniesz, jeśli starszy detektor też wygra z CSRNet, a jaki, jeśli przegra?
- [ ] Kolejność zadań na PLGrid (gdy GPU jest mało, niższe punkty odpadają pierwsze)
    -   1. brakujące ziarna YOLO26 (dziś na noc); 2) CSRNet z karą za liczbę w stracie, 2 wartości λ (sugestia promotora, sobota rano); 3) dodatkowe ziarna CSRNet 120 epok, jeśli wygra na walidacji; 4) YOLOv8m i YOLO11m; 5) test generalizacji (znane vs nowe pola); 6) CSRNet z losowaniem ważonym gęstością; 7) mozaika albo Bayesian Loss (decyzja 8.12). Wszystko, co ma trafić do pracy, musi się skończyć do 13.12.
- [ ] Test generalizacji: znane pola vs nowe pola (osobny podrozdział)
    - Po co: sprawdzić hipotezę, że detektor lepiej znosi przejście na nowe pola niż CSRNet (to tłumaczyłoby, dlaczego w CSNet na losowym podziale wygrywa CSRNet, a u Ciebie YOLO).
    - Jak: (1) zdjęcia z **domen treningowych** dziel losowo, osobno w każdej domenie: 80% do treningu, 20% jako test „znanych pól”. Zapisz listę zdjęć do pliku, stałe ziarno; sprawdź, czy duplikaty tego samego zdjęcia nie trafiły do obu części. (2) Wytrenuj wybrany wariant CSRNet i wybrany wariant YOLO na tych 80%, z tą samą regułą wyboru epoki i progu (oficjalna walidacja, jak dotychczas). (3) Ocena tych samych modeli na dwóch zbiorach: 20% „znanych pól” i oficjalnym teście z nowymi polami. Domeny testowe nie mogą trafić do treningu.
    - Co porównać: o ile rośnie błąd przy przejściu ze znanych na nowe pola, osobno dla CSRNet i YOLO. Rozkład liczby kłosów w obu zbiorach testowych jest inny, więc porównuj błąd względny (rMAE) i błąd w grupach gęstości, a nie samo MAE.
    - Koszt: 2 treningi (po 1 ziarnie; 3 ziarna, jeśli starczy GPU). Wynik testowy na nowych polach dla tych modeli to nowy, jednorazowy pomiar, więc regułę zapisz przed startem.
    - Dokumentuj: plik z podziałem, reguła, tabela 2×2 (metoda × znane/nowe pola) z rMAE; zdanie wniosku. W pracy: osobny podrozdział „Generalizacja na nowe domeny”, a w dyskusji odwołanie do różnicy względem CSNet.
    - Pojęcia: in-domain vs out-of-domain, generalizacja domenowa, przesunięcie domen (I.7, \[20\]).
    - **Ty:** robisz podział, uruchamiasz treningi, interpretujesz tabelę 2×2.
    - **Czat:** napisze skrypt podziału (z kontrolą duplikatów) i pomoże zinterpretować wynik.
    - **Sprawdź się:** dlaczego porównujesz rMAE, a nie MAE? Dlaczego domeny testowe nie mogą trafić do treningu nawet w tym eksperymencie?

### sob 28.11, blok A (rano): 120 epok, nowe zadania na PLGrid, rysunki dla promotora

Sobota to duży dzień: bloki A → B → C → D → E. Najpierw A, żeby GPU pracowało, kiedy Ty robisz analizy. Analizy z bloków B–E robisz na aktualnie najlepszym CSRNet; jeśli wybierzesz model 120 epok, notebooki od razu liczą na nim.

- [ ] Analiza treningu 120 epok i decyzja
    - Jak: krzywe MAE walidacji 60 vs 120 epok na jednym wykresie; MAE, RMSE i MAE w grupach gęstości dla najlepszej epoki obu. Decyzja według zapisanej reguły (najniższe MAE walidacji). Jeśli 120 epok wygrywa: jedna ocena testowa (`--confirm-test`, wpis w dzienniku), nowy CSV, a na PLGrid 2 kolejne ziarna z tą samą konfiguracją. Jeśli nie: zostajesz przy obecnym, a 120 epok opisujesz w pracy jako sprawdzenie niedotrenowania.
    - Dokumentuj: wykres krzywych, tabela 60 vs 120, decyzja i dlaczego, epoka najlepszego modelu.
    - **Ty:** robisz wykres i podejmujesz decyzję według reguły.
    - **Czat:** narysuje i porówna krzywe z wysłanych logów, sprawdzi, czy decyzja zgadza się z regułą.
    - **Sprawdź się:** w której epoce był najlepszy model przy 120 epokach? Jeśli blisko końca, co to znaczy? Jeśli w połowie, co to znaczy? Czy poprawa jest większa niż rozrzut między ziarnami (ok. 0,1 MAE na walidacji)?
- [ ] CSRNet z karą za złą liczbę obiektów (sugestia promotora)
    - Jak: do straty MSE dodajesz składnik λ · |suma mapy / 100 − liczba kłosów|, liczony dla każdego wycinka w paczce. Dwie wartości λ (np. 0,01 i 0,1), reszta jak w najlepszej konfiguracji (jedna zmiana naraz). Wybór λ i epoki na walidacji. Najpierw krótki test na kilku obrazach, czy strata maleje, potem dwa zadania na PLGrid.
    - Dokumentuj **przed** startem: hipoteza („kara za liczbę zmniejszy zaniżanie w gęstych łanach”), wartości λ, reguła wyboru. W pracy powołujesz się na to, że to zmiana zasugerowana przez promotora i jedna zmiana względem modelu bazowego.
    - **Ty:** wprowadzasz zmianę w `train.py`, uruchamiasz test i zadania.
    - **Czat:** napisze dokładnie te kilka linii zmiany w funkcji straty (wyślij fragment `train.py` z obliczaniem straty) i pomoże dobrać zakres λ.
    - **Sprawdź się:** dlaczego sama strata liczby byłaby słaba, a jako dodatek do MSE ma sens? Co się stanie, jeśli λ będzie za duże?
- [ ] Uruchom inne wersje YOLO i (jeśli starczy GPU) test generalizacji
    - Jak: zadania z bloku piątkowego (YOLOv8m, YOLO11m; podział „znane vs nowe pola”). Uruchom je, gdy zwolnią się GPU po nocnych ziarnach YOLO26.
- [ ] Dwa rysunki wyjaśniające (promotor pytał o „nasycenie” i „jądro Gaussa”)
    - Jak: (1) zdjęcie → punkty w środkach ramek → mapa gęstości (trzy panele obok siebie), z podpisem „suma mapy = liczba kłosów”; (2) wykres rozrzutu prawda vs predykcja dla modelu bazowego i modelu z augmentacją skali, na którym widać „sufit” ok. 100 kłosów i jego zniknięcie.
    - Po co: promotor nie zrozumiał tych pojęć z maila, więc recenzent i jury też mogą nie zrozumieć. Te dwa rysunki pójdą do pracy, na slajdy i do odpowiedzi promotorowi.
    - **Ty:** generujesz rysunki ze swoich danych.
    - **Czat:** napisze kod obu rysunków i pomoże ułożyć dwuzdaniowe wyjaśnienia.
    - **Sprawdź się:** czy umiesz wyjaśnić nasycenie i jądro Gaussa komuś, kto nie zna uczenia maszynowego, w 30 sekund każde?

### sob 28.11, blok B: od ilu kłosów błąd zaczyna rosnąć

- [ ] Wykres rozrzutu: prawdziwa liczba vs predykcja, CSRNet i YOLO na jednym wykresie, z linią y = x
    - Jak: punkty półprzezroczyste, bo jest ich 1381. Linia y = x pokazuje, gdzie model zaniża (punkty pod linią).
    - **Ty:** uruchamiasz notebook na swoich CSV i oceniasz wykres.
    - **Czat:** napisze kod wykresu (wystarczy wysłać nagłówki kolumn CSV albo kilka wierszy).
    - **Sprawdź się:** co oznacza punkt pod linią y = x? Jak na tym wykresie widać „sufit” predykcji?
- [ ] Błąd w przedziałach liczby kłosów
    - Jak: przedziały o stałej szerokości (np. co 20 kłosów), ustalone **przed** patrzeniem na wynik. W każdym: liczba zdjęć, MAE, rMAE (MAE / średnia prawdziwa liczba) i bias. Wykres rMAE i biasu względem środka przedziału, obie metody.
    - Dokumentuj: tabela + wykres; zdanie typu „błąd względny CSRNet przekracza X% od ok. Y kłosów”. To jest odpowiedź na pierwsze pytanie referatu.
    - Pojęcia: błąd względny, dlaczego MAE naturalnie rośnie z liczbą obiektów (I.7).
    - **Ty:** ustalasz szerokość przedziałów przed patrzeniem na wynik i formułujesz wniosek.
    - **Czat:** napisze funkcję liczącą metryki w przedziałach i sprawdzi Twoje zdanie wniosku.
    - **Sprawdź się:** dlaczego MAE rośnie z liczbą kłosów nawet u „równie dobrego” modelu? Co mówi rMAE, czego nie mówi MAE?
- [ ] Wykres Blanda–Altmana
    - Jak: oś X = średnia z prawdy i predykcji, oś Y = predykcja − prawda; pozioma linia średniej różnicy i granice ±1,96 odchylenia standardowego.
    - Dokumentuj: czy różnica rośnie z liczbą kłosów (nachylenie chmury punktów).
    - Pojęcia: zgodność dwóch metod pomiaru, granice zgodności (I.7, bibliografia \[27\]).
    - **Ty:** rysujesz wykres i opisujesz, co widać.
    - **Czat:** napisze kod i pomoże odczytać granice zgodności.
    - **Sprawdź się:** co znaczy, że średnia różnica jest ujemna? Co znaczy chmura opadająca w prawo?

### sob 28.11, blok C: które pola są najtrudniejsze

- [ ] Tabela i wykres domen
    - Jak: dla każdej z 18 domen testowych: liczba zdjęć, średnia liczba kłosów, MAE, rMAE i bias obu metod. Wykres słupkowy rMAE, domeny posortowane według średniej liczby kłosów.
    - Dokumentuj: 3 najtrudniejsze i 3 najłatwiejsze domeny, z liczbami; czy trudne = gęste, czy nie zawsze.
    - Pojęcia: domena, przesunięcie domen (I.7).
    - **Ty:** liczysz tabelę i wybierasz domeny do omówienia.
    - **Czat:** napisze grupowanie po domenach i wykres, pomoże zauważyć wzorce.
    - **Sprawdź się:** czy najtrudniejsze domeny to zawsze najgęstsze? Jeśli nie, co jeszcze może je wyróżniać?
- [ ] Rozmiar kłosów w domenach
    - Jak: z adnotacji policz szerokość, wysokość i pole ramek. Wykres pudełkowy pola ramki per domena: treningowe vs testowe. Szczególnie KSU, UQ, Terraref.
    - Dokumentuj: czy domeny z dużym błędem mają kłosy wyraźnie mniejsze lub większe niż w treningu. To pierwsza wskazówka do pytania „skąd zaniżanie”.
    - Pojęcia: skala obiektów, augmentacja skali (I.6).
    - **Ty:** liczysz rozmiary z adnotacji i porównujesz z błędami domen.
    - **Czat:** napisze kod wykresu pudełkowego i pomoże połączyć rozmiar z biasem.
    - **Sprawdź się:** dlaczego augmentacja skali mogła zaszkodzić w domenie z dużymi kłosami?

### sob 28.11, blok D: czy różnice są prawdziwe

- [ ] Bootstrap w parach: CSRNet vs YOLO
    - Jak: funkcja z notatek (III.2). Dwa warianty: losowanie zdjęć i losowanie domen. Całość + każda grupa gęstości. 10 000 powtórzeń, stałe ziarno.
    - Dokumentuj: tabela: różnica MAE i 95% przedział dla każdego wariantu. Zdanie: które różnice są istotne, a które nie.
    - Pojęcia: przedział ufności, bootstrap, porównanie w parach, niezależność obserwacji (III.2).
    - **Ty:** uruchamiasz funkcję na swoich CSV i interpretujesz przedziały.
    - **Czat:** dostosuje funkcję z notatek do Twoich plików albo policzy bootstrap, jeśli wyślesz CSV.
    - **Sprawdź się:** co znaczy, że przedział różnicy MAE nie obejmuje zera? Dlaczego bootstrap po domenach daje szersze przedziały i który jest uczciwszy?
- [ ] Skrypt zapisujący mapy i detekcje
    - Jak: uruchom najlepszy checkpoint CSRNet i YOLO na zbiorze testowym (Colab, ok. pół godziny); zapisz mapy CSRNet (`.npy`, 128×128) i detekcje YOLO (ramki + pewność). To nie jest nowa ocena modelu, tylko zapis tego, co już policzyłaś; sprawdź, czy sumy map zgadzają się z CSV.
    - Dokumentuj: ścieżki do plików, commit skryptu.
    - **Ty:** uruchamiasz skrypt w Colabie i sprawdzasz, czy sumy map zgadzają się z CSV.
    - **Czat:** napisze skrypt na podstawie Twojego `evaluate.py` (wyślij go).
    - **Sprawdź się:** dlaczego zapisanie map i detekcji to nie jest „ponowne użycie testu”?
- [ ] GAME i ujemna masa (z zapisanych map)
    - Jak: zsumuj mapę przewidzianą i referencyjną w kratkach 2×2, 4×4, 8×8; GAME(L) = suma błędów po kratkach, uśredniona po zdjęciach. Osobno: suma ujemnych wartości mapy na zdjęcie.
    - Dokumentuj: tabela GAME(0–3); średnia i maksymalna ujemna masa.
    - Pojęcia: GAME, znoszenie się błędów (I.2), wyjście bez aktywacji (I.4).
    - **Ty:** liczysz GAME i ujemną masę, oceniasz, czy to problem.
    - **Czat:** napisze funkcję GAME (kilka linii numpy).
    - **Sprawdź się:** model ma MAE = 0, a GAME(2) = 20 na zdjęciu. Co to znaczy? Skąd w mapie wartości ujemne?
- [ ] Lektura: Bouthillier i in. 2021 \[23\], wnioski (pół godziny, przed bootstrapem)
    - Po co: wyjaśnia, dlaczego wynik z jednego ziarna może być przypadkowy; argument na obronę.

### sob 28.11, blok E (jeśli nie zdążysz: niedziela rano): galeria błędów i „skąd zaniżanie”

- [ ] Galeria najpoważniejszych pomyłek
    - Jak: posortuj zdjęcia po |błędzie|; weź po 4–6 najgorszych dla każdej metody i 2 dobre dla porównania. Dla każdego: zdjęcie z ramkami GT, detekcje YOLO, mapa CSRNet nałożona półprzezroczyście. Podpis: domena, prawda, predykcje.
    - Dokumentuj: przy każdym zdjęciu jedno zdanie, co widać („gęstość na liściach”, „zasłonięte kłosy pominięte”, „adnotacje obejmują kłosy ledwo widoczne”).
    - Osobno: najgorsze zdjęcia z Terraref (RMSE dużo większe od MAE oznacza kilka katastrof). Sprawdź, czy to zdjęcia prawie bez kłosów, z nietypowym światłem, albo znany duplikat w Terraref_2 (indeksy 98 i 1142).
    - **Ty:** patrzysz na zdjęcia i piszesz przy każdym jedno zdanie obserwacji (to Twoja praca, nie czatu).
    - **Czat:** napisze kod siatki rysunków z nakładkami; może też obejrzeć wysłane obrazki i porównać swoje obserwacje z Twoimi.
    - **Sprawdź się:** po czym na mapie poznasz, że CSRNet liczy liście zamiast kłosów?
- [ ] Trzy hipotezy zaniżania
    - Jak: (H1) rozmiar: wykres biasu domeny względem mediany rozmiaru ramki; (H2) zasłanianie i etykiety: obserwacje z galerii, liczba kłosów GT, których YOLO nie wykryło, na kilku gęstych zdjęciach; (H3) ciągnięcie do średniej: nachylenie prostej predykcja vs prawda (nachylenie < 1 = zaniżanie rośnie z liczbą).
    - Dokumentuj: dla każdej hipotezy: co sprawdziłaś, co wyszło, czy dane ją wspierają. Uczciwie, także „nie da się rozstrzygnąć”.
    - Pojęcia: regresja do średniej, MSE faworyzuje średnią (I.5), NMS przy zasłanianiu (I.6).
    - **Ty:** dla każdej hipotezy decydujesz, czy dane ją wspierają.
    - **Czat:** policzy nachylenie prostej i wykres biasu względem rozmiaru, zagra adwokata diabła dla Twoich wniosków.
    - **Sprawdź się:** co znaczy nachylenie predykcja vs prawda równe 0,8? Jak MSE może powodować zaniżanie?
- [ ] Kalibracja liniowa CSRNet na walidacji (część porównania wyrównanego)
    - Jak: dopasuj y = a·ŷ + b na **walidacji**, zastosuj na teście. Podaj jako analizę dodatkową, z uwagą, że walidacja ma tylko 54 zdjęcia >54.
    - Pojęcia: kalibracja; dlaczego próg YOLO to też rodzaj kalibracji (III.3 pkt 3).
    - **Ty:** dopasowujesz mnożnik a na walidacji i oceniasz efekt w grupach gęstości.
    - **Czat:** napisze kod przeszukania a i pomoże zinterpretować, gdy poprawi jedne grupy, a pogorszy inne.
    - **Sprawdź się:** dlaczego a dobierasz na walidacji, a nie na teście? Dlaczego to odpowiednik progu pewności YOLO?

### ndz 29.11: augmentacja i podsumowanie tygodnia

- [ ] Zestawienie wpływu augmentacji
    - Jak: CSRNet: tabela wariantów z walidacji (jedna zmiana naraz) i dwa warianty na teście, z ziarnami. YOLO: `default` vs `geom`, a gdy przyjdą nowe ziarna, średnia ± rozrzut. Wykres: zmiana MAE w domenach po dodaniu augmentacji skali.
    - Dokumentuj: gdzie augmentacja pomaga (UQ), gdzie szkodzi (KSU, Terraref), dlaczego to może mieć związek z rozmiarem kłosów ze środy.
    - Pojęcia: augmentacja, ablacja, „jedna zmiana naraz” (III.1).
    - **Ty:** zestawiasz tabele i formułujesz, gdzie augmentacja pomaga, a gdzie szkodzi.
    - **Czat:** pomoże zrobić wykres zmian w domenach i sprawdzi, czy wniosek wynika z danych.
    - **Sprawdź się:** dlaczego augmentacja, która pomogła na walidacji, mogła zaszkodzić na części domen testowych?
- [ ] Protokół pracy CSNet (zrobione 22.11)
    - Jak: w artykule Li i in. 2024 znajdź, jakiego podziału GWHD 2021 użyli i jak trenowali CSRNet.
    - Dokumentuj: użyli losowego podziału 80/10/10 (5206/651/652 obrazów) i obrazów przeskalowanych do 512×512, więc ich test pochodzi z tych samych pól co trening. Ich wyników (CSRNet 5,88, YOLOv8 8,96) nie da się wprost porównać z Twoim testem na nowych polach. Zdanie o tym trafia do dyskusji.
- [ ] **Kamień milowy:** `results/analysis/podsumowanie.md`
    - Jak: wszystkie tabele i rysunki tygodnia w jednym pliku, pod każdym 1–2 zdania wniosku. To jest szkic rozdziału „Wyniki” i źródło slajdów.
    - **Ty:** piszesz zdania wniosków pod każdą tabelą i rysunkiem.
    - **Czat:** przeczyta plik i zada pytania jak recenzent: czego brakuje, co jest słabo poparte.
    - **Sprawdź się:** czy umiesz w 3 zdaniach powiedzieć, kiedy, gdzie i dlaczego modele się mylą?
- [ ] Rozdziel efekt augmentacji skali i harmonogramu cosinusowego
    - Jak: `geom_scale` + cosinus to dwie zmiany względem `crop_only`. Sprawdź, czy masz checkpoint `geom_scale` ze stałym krokiem uczenia (był w serii wariantów). Jeśli tak: jedna ocena testowa, opisana jako analiza po fakcie, zapisana w dzienniku jako użycie testu. Jeśli nie: w pracy piszesz, że efekt dotyczy kombinacji.
    - Dokumentuj: tabela crop_only / geom_scale / geom_scale + cosinus na walidacji i (jeśli zrobione) na teście, w podziale na domeny KSU, UQ, Terraref.
- [ ] Tabela kosztu obu metod
    - Jak: liczba parametrów (`sum(p.numel() for p in model.parameters())`), czas treningu z logów, czas wnioskowania na jedno zdjęcie 1024×1024 (średnia ze 100 zdjęć, ten sam GPU).
    - Dokumentuj: tabela do rozdziału „Wyniki”; jedno zdanie, czy lepszy wynik YOLO kosztuje więcej obliczeń.
- [ ] Zestawienie skali: GWHD vs zbiory tłumów
    - Jak: dla GWHD masz średnią liczbę kłosów na zdjęcie i medianę rozmiaru ramki. Dla 1–2 zbiorów tłumów (np. ShanghaiTech) weź średnią liczbę osób na zdjęcie z artykułu MCNN \[2\]. Bez treningów, tylko liczby.
    - Dokumentuj: mała tabela do dyskusji, która uzasadnia zdanie „gęsto w GWHD to nie gęsto w tłumie”.
- [ ] Krótka odpowiedź promotorowi
    - Jak: podziękowanie za odpowiedzi; po 2 zdania wyjaśnienia „nasycenia” i „jądra Gaussa” z rysunkami z bloku A; informacja, że przyjęłaś porównanie praktyczne jako główne, testujesz karę za liczbę w stracie i porównujesz wersje YOLO pod kątem małych obiektów.
    - **Czat:** pomoże zredagować maila.
- [ ] Opcjonalnie: CSRNet z losowaniem zdjęć ważonym gęstością („rozład danych w treningu” według promotora)
    - Jak: w DataLoaderze `WeightedRandomSampler`, wagi zdjęć takie, żeby każda grupa gęstości (≤34, 35–54, >54) była losowana mniej więcej tak samo często. Jedna zmiana względem najlepszej konfiguracji, wybór na walidacji.
    - **Ty:** wprowadzasz zmianę i uruchamiasz na PLGrid. **Czat:** napisze kod samplera.
    - **Sprawdź się:** czym różni się zmiana rozkładu w treningu od zmiany kryterium wyboru na walidacji? Dlaczego promotor uważa, że to pierwsze jest ważniejsze?

## Tydzień 2 (30.11–7.12): referat i konferencja

Cel tygodnia: 12-minutowy referat z jedną wyraźną historią, przeprowadzony na głos co najmniej trzy razy. Punktacja jury: oryginalność do 20, wartość merytoryczna do 16, sposób referowania do 6, strona wizualna do 6, zmieszczenie się w 12 minutach do 4.

### pon 30.11: scenariusz

- [ ] Historia referatu w 6 zdaniach
    - Jak: zanim zrobisz slajd, napisz: problem → dwie metody → pytanie → jak sprawdziłaś → co wyszło (kiedy, gdzie, dlaczego) → co z tego wynika. Każde zdanie to 1–3 slajdy.
    - **Ty:** piszesz 6 zdań sama, z pamięci, bez otwierania wyników.
    - **Czat:** powie, czy historia jest spójna i czy wnioski wynikają z danych.
    - **Sprawdź się:** czy umiesz opowiedzieć cały referat w minutę komuś spoza informatyki?
- [ ] Plan slajdów (ok. 11, czyli ok. 1 minuta na slajd)
    - Jak: proponowany układ:
        1. Tytuł
        2. Problem: zdjęcie łanu, po co liczyć kłosy
        3. Ramka czy mapa? Te same zdjęcie z detekcjami i z mapą gęstości obok siebie
        4. Pytanie badawcze i hipoteza
        5. Dane i protokół: GWHD 2021, nowe pola w teście, ten sam test dla obu metod
        6. Wynik ogólny z baseline'em i przedziałami ufności
        7. Kiedy: błąd względem liczby kłosów
        8. Gdzie: najtrudniejsze pola
        9. Dlaczego: zaniżanie i trzy hipotezy
        10. Galeria pomyłek: co model widzi
        11. Augmentacja: pomaga tu, szkodzi tam (i rozjazd walidacja–test)
        12. Wnioski i co dalej (np. zdjęcia z drona)
    - Dokumentuj: plan w dzienniku; zapisz, który rysunek z tygodnia 1 idzie na który slajd.
    - **Ty:** decydujesz, które wyniki są najważniejsze i co wypada.
    - **Czat:** zaproponuje poprawki układu i podpowie, gdzie jury może się zgubić.
    - **Sprawdź się:** który slajd jest najważniejszy i co ma zapamiętać z niego jury?
- [ ] Lektura: CSRNet \[3\] w całości i Lempitsky i Zisserman \[1\], wstęp i sekcja 2
    - Po co: przed slajdami musisz znać swój model i definicję mapy gęstości ze źródła, bo jury zapyta o metodę. Po lekturze: umiesz narysować mapę dla 3 punktów i wyjaśnić konfiguracje A–D z CSRNet.

### wt 1.12: rysunki w jakości na slajd

- [ ] Ujednolicone rysunki
    - Jak: ta sama para kolorów dla CSRNet i YOLO na **wszystkich** wykresach; czcionki min. 16–18 pt po wstawieniu na slajd; tytuł wykresu jako wniosek („Błąd CSRNet rośnie szybciej z liczbą kłosów”), a nie opis osi. Eksport PNG (slajdy) i PDF (praca) z jednego skryptu.
    - Dokumentuj: skrypt rysunków w repo; te same pliki pójdą do pracy.
    - **Ty:** uruchamiasz skrypt i oceniasz czytelność na rzutniku (oddal ekran).
    - **Czat:** napisze jeden wspólny styl wykresów (kolory, czcionki) dla wszystkich rysunków.
    - **Sprawdź się:** czy każdy wykres ma tytuł będący wnioskiem, a nie opisem osi?
- [ ] Rysunek „ramka czy mapa”
    - Jak: jedno zdjęcie testowe o średniej gęstości: lewa połowa z ramkami YOLO, prawa z mapą CSRNet. To najważniejszy slajd dla jury spoza widzenia komputerowego.
    - **Ty:** wybierasz zdjęcie i generujesz obie połówki.
    - **Czat:** napisze kod nakładki ramek i mapy na jedno zdjęcie.
    - **Sprawdź się:** jak w 20 sekund wyjaśnisz, czym różni się lewa połowa od prawej?

### śr 2.12: pierwsza wersja slajdów (kamień milowy)

- [ ] Slajdy według planu
    - Jak: sprawdź, czy wydział albo konferencja ma szablon. Na slajdzie jedna myśl, mało tekstu, liczby zaokrąglone (MAE 9,1, nie 9,1347). Wzór najwyżej jeden (suma mapy = liczba obiektów).
    - Dokumentuj: wersja slajdów z datą w nazwie pliku.
    - **Ty:** robisz slajdy (to Twoje wystąpienie i Twój styl).
    - **Czat:** może zrobić szkic talii z Twoich rysunków i planu albo przejrzeć Twoją wersję i wskazać przeciążone slajdy.
    - **Sprawdź się:** czy na każdym slajdzie jest najwyżej jedna myśl? Czy liczby są zaokrąglone?

### czw 3.12: nowe ziarna i pierwsza próba

- [ ] Wyniki nowych ziaren YOLO
    - Jak: jeśli zadania skończone: wybór według zapisanej reguły, jedna ocena testowa każdego ziarna, średnia ± rozrzut. Uruchom ponownie notebooki z tygodnia 1 (dlatego mają czytać CSV, a nie liczby wpisane ręcznie).
    - Dokumentuj: nowe liczby w podsumowaniu; czy wnioski się zmieniły.
    - **Ty:** stosujesz zapisaną regułę wyboru, uruchamiasz test raz i notujesz to w dzienniku.
    - **Czat:** policzy średnią ± rozrzut i powie, czy wnioski się zmieniły.
    - **Sprawdź się:** czy zysk `geom` nad `default` u YOLO jest większy niż rozrzut między ziarnami?
- [ ] Próba 1 na głos, ze stoperem
    - Jak: od początku do końca, bez przerywania. Zapisz czas każdego slajdu. Za długo? Skracaj tekst mówiony, nie usuwaj wniosków.
    - **Ty:** mówisz na głos, mierzysz czas każdego slajdu.
    - **Czat:** pomoże skrócić tekst mówiony slajdów, które trwają za długo.
    - **Sprawdź się:** czy mieścisz się w 11 minutach (minuta zapasu na nerwy)?
- [ ] Wyniki „poprawionego” CSRNet
    - Jak: jeśli według zapisanej reguły jest lepszy na walidacji: jedna ocena testowa, nowy CSV, ponowne uruchomienie notebooków z tygodnia 1 i podmiana rysunków na slajdach. Jeśli nie jest lepszy: zostajesz przy obecnym modelu, a nieudany wariant opisujesz w pracy jako eksperyment (to też wynik).
    - Dokumentuj: wynik walidacyjny, decyzja i dlaczego, ewentualnie nowe liczby testowe.
    - **Ty:** decydujesz według zapisanej reguły, nie według tego, co chciałabyś zobaczyć.
    - **Czat:** sprawdzi, czy decyzja zgadza się z regułą, i pomoże podmienić liczby w podsumowaniu.
    - **Sprawdź się:** jeśli poprawiony model jest lepszy na walidacji, ale gorszy na teście, który raportujesz jako główny i dlaczego?
- [ ] Wyniki innych detektorów (YOLOv8m, ewentualnie Faster R-CNN / YOLOv3u)
    - Jak: każdy detektor wybrany na walidacji, jedna ocena testowa, dopisany do tabeli głównej i do wykresu błędu względem liczby kłosów. Na slajdzie 6 albo 11: czy starsze detektory też wygrywają z CSRNet?
    - Dokumentuj: jedno zdanie wniosku: czy przewaga zależy od generacji detektora.
    - **Ty:** dopisujesz wyniki do tabeli i formułujesz wniosek.
    - **Czat:** pomoże ułożyć „drabinkę” jako jeden czytelny wykres.
    - **Sprawdź się:** czy przewaga detekcji zależy od generacji detektora? Co to mówi o „metodzie” vs „modelu”?
- [ ] Wyniki testu generalizacji (jeśli treningi się skończyły)
    - Jak: tabela 2×2 z rMAE (CSRNet / YOLO × znane / nowe pola). Jeśli CSRNet traci wyraźnie więcej niż YOLO, to mocny slajd do części „dlaczego”. Jeśli nie zdąży na konferencję, idzie tylko do pracy (termin 13.12).
    - **Ty:** liczysz tabelę 2×2 i decydujesz, czy idzie na slajd.
    - **Czat:** pomoże zinterpretować, jeśli wynik jest niejednoznaczny.
    - **Sprawdź się:** która metoda traci więcej przy przejściu na nowe pola i co to znaczy dla praktyki?

### pt 4.12: opinia z zewnątrz i pytania

- [ ] Pokaż referat komuś spoza projektu
    - Jak: osoba z koła, koleżanka, ewentualnie promotor. Pytaj: „co zapamiętałaś?” i „gdzie się zgubiłaś?”.
    - **Ty:** pokazujesz referat i notujesz, gdzie słuchacz się zgubił.
    - **Czat:** może zagrać krytycznego jurora i zadać pytania do slajdów (wyślij PDF).
- [ ] Lista 10 pytań od jury z odpowiedziami
    - Jak: zacznij od bloków „Sprawdź się” w notatkach i od III.3. Na pewno: „Dlaczego CSRNet, a nie nowszy model?”, „Skąd wiadomo, że różnice nie są przypadkowe?”, „Czy to działa z drona?”, „Dlaczego YOLO wygrało?” (jeśli wygra), „Czym to się różni od literatury?”.
    - Dokumentuj: pytania i odpowiedzi w osobnym pliku; przydadzą się na obronie.
    - **Ty:** piszesz odpowiedzi sama i ćwiczysz je na głos.
    - **Czat:** dopisze trudne pytania, których nie przewidziałaś, i sprawdzi Twoje odpowiedzi.
    - **Sprawdź się:** czy na każde pytanie odpowiadasz w 30–60 sekund, bez czytania?

### sob 5.12: poprawki i próby

- [ ] Poprawki po opinii
- [ ] Próba 2 i 3, jedna nagrana telefonem
    - Jak: obejrzyj nagranie: tempo, „yyy”, czy patrzysz na jury, czy na ekran.
    - **Ty:** nagrywasz i oglądasz.
    - **Czat:** jeśli wyślesz transkrypcję albo tekst mówiony, wskaże niejasne miejsca.
- [ ] Eksport PDF i kopie
    - Jak: PDF + plik źródłowy na pendrive, w mailu do siebie i w chmurze. Sprawdź PDF na innym komputerze (czcionki, rysunki).

### ndz 6.12: lekko

- [ ] Jedna spokojna próba
- [ ] Sprawdź program: sala, godzina sekcji, kolejność referatów
- [ ] Odpoczynek

### pon 7.12: konferencja

- [ ] Przyjdź wcześniej, sprawdź projektor i pilota
- [ ] Referat
- [ ] Zapisz pytania jury zaraz po wystąpieniu
    - Dokumentuj: pytania, Twoje odpowiedzi i co było słabe. To bezcenny materiał do dyskusji w pracy i na obronę.
    - **Ty:** zapisujesz pytania na gorąco, zanim zapomnisz.
    - **Czat:** pomoże później przypisać każde pytanie do miejsca w pracy.

## Tydzień 3 (8–13.12): wnioski z konferencji i rozdział „Wyniki”

Cel tygodnia: rozdział „Wyniki” napisany samodzielnie i wysłany promotorowi. Jeśli robisz dodatkowy eksperyment, to tylko jeden, uruchomiony najpóźniej 9.12.

### wt 8.12: wnioski i decyzja o eksperymencie

- [ ] Lista zmian po konferencji
    - Jak: przejrzyj zapisane pytania jury. Każde pytanie to albo zdanie w dyskusji, albo dodatkowa analiza, albo ograniczenie do opisania.
    - Dokumentuj: tabela pytanie → gdzie w pracy odpowiadam.
    - **Ty:** decydujesz, które pytania są ważne dla pracy.
    - **Czat:** pomoże przypisać pytania do rozdziałów i zaproponuje, jak na nie odpowiedzieć w tekście.
    - **Sprawdź się:** które pytanie jury było najtrudniejsze i dlaczego?
- [ ] Decyzja: dodatkowy eksperyment czy nie
    - Jak: najwyżej jeden, z listy: (a) zmniejszone zdjęcia jako symulacja wyższego lotu drona, (b) CSRNet z Bayesian Loss zamiast MSE, (c) wrażliwość na σ, (d) CSRNet z mozaiką (4 wycinki sklejone w jeden razem z mapami; suma się zgadza) jako krok w stronę augmentacji YOLO. Wybierz ten, który odpowiada na najważniejsze pytanie z konferencji. Jeśli żaden nie jest potrzebny, nie rób żadnego: lepsza praca bez niego niż niedokończony.
    - Dokumentuj **przed** startem: hipoteza, co jest jedyną zmianą, reguła wyboru modelu na walidacji, liczba ziaren, kiedy uruchomisz test.
    - Pojęcia: ablacja, reguła wyboru modelu, strata Bayesian Loss (I.5) albo skala obiektów (I.6).
    - **Ty:** podejmujesz decyzję i zapisujesz hipotezę oraz regułę przed startem.
    - **Czat:** oszacuje koszt każdej opcji i pomoże ją wdrożyć (np. kod Bayesian Loss albo mozaiki).
    - **Sprawdź się:** na jakie pytanie z konferencji odpowiada wybrany eksperyment? Czy zdąży się do 13.12?
- [ ] Lektura: DM-Count \[7\] (wstęp, dlaczego Gauss szkodzi) i Gulrajani i Lopez-Paz \[20\] (sekcja o wyborze modelu)
    - Po co: DM-Count przed decyzją o ewentualnej nowej stracie; Gulrajani przed dyskusją o rozjeździe walidacja–test.

### śr 9.12: plan rozdziału „Wyniki”

- [ ] Uruchom eksperyment na PLGrid (jeśli zdecydowałaś)
- [ ] Konspekt rozdziału
    - Jak: z `podsumowanie.md` ułóż podrozdziały w tej samej kolejności co referat: przebieg treningu i wybór modelu → wynik główny (z baseline'em i przedziałami), głównie w porównaniu praktycznym (każda metoda w zalecanym ustawieniu; tak wybrał promotor), a porównanie wyrównane (te same augmentacje, kalibracja CSRNet) jako analiza dodatkowa; potem porównanie wersji YOLO pod kątem małych obiektów i wariant CSRNet z karą za liczbę → generalizacja: znane vs nowe pola → wybór modelu na walidacji zbalansowanej względem gęstości → błąd względem liczby kłosów → domeny → przyczyny zaniżania → galeria → augmentacja → analizy dodatkowe. Pod każdym 3–5 punktów, które muszą paść.
    - Pojęcia: różnica między „Wynikami” (co wyszło, bez interpretacji) a „Dyskusją” (co to znaczy i dlaczego).
    - **Ty:** układasz konspekt z własnych notatek i z „Mapy pisania” (wiersz „Wyniki”).
    - **Czat:** sprawdzi, czy kolejność jest logiczna i czy niczego nie brakuje.
    - **Sprawdź się:** czym różni się zdanie do „Wyników” od zdania do „Dyskusji”? Podaj przykład z własnych danych.
- [ ] Analiza: wybór modelu na walidacji zbalansowanej względem gęstości (osobny podrozdział, bez GPU)
    - Po co: walidacja ma 78% rzadkich zdjęć i 4% gęstych, a test 31% i 38%. Pytanie: czy kryterium wyboru, które waży grupy gęstości tak jak w teście, wybrałoby inny (lepiej przenoszący się) model?
    - Jak: dla każdego wariantu i każdej oceny walidacyjnej (co 2 epoki) policz trzy kryteria: (a) zwykłe MAE walidacji, (b) średnia MAE trzech grup z równymi wagami, (c) MAE ważone udziałem grup w teście (0,31 / 0,32 / 0,38; to tylko proporcje grup, nie wyniki testu). Zobacz, który wariant i którą epokę wybiera każde kryterium. Jeśli w logach nie masz MAE per grupa dla każdej oceny, wystarczą zapisane najlepsze checkpointy (wybór wariantu zamiast epoki).
    - Uczciwość: wyniki testowe tych modeli już znasz, więc to **analiza po fakcie**, tak ją nazywasz. Model główny zostaje wybrany pierwotną regułą. Wartość tej analizy: pokazuje, czy problem wynikał z kryterium wyboru, i daje rekomendację na przyszłość.
    - Dokumentuj: tabela kryterium → wybrany model → jego MAE testowe; zdanie wniosku.
    - Pojęcia: wybór modelu przy przesunięciu domen \[20\], ważenie grup, analiza post hoc.
    - **Ty:** liczysz trzy kryteria i opisujesz, czy wybrałyby inny model.
    - **Czat:** napisze kod (wyślij logi walidacji z MAE w grupach) i pomoże uczciwie sformułować wniosek jako analizę po fakcie.
    - **Sprawdź się:** dlaczego wagi z proporcji grup w teście to nie jest użycie wyników testu? Dlaczego model główny i tak zostaje wybrany pierwotną regułą?

### czw 10.12 – pt 11.12: pisanie „Wyników”

- [ ] Pierwsza wersja wszystkich podrozdziałów
    - Jak: metoda z „Zasad” pkt 4 (zamknięty stary tekst, piszesz z konspektu). Każdy rysunek i każda tabela ma w tekście zdanie, które mówi, co z niego wynika. Czas przeszły, forma bezosobowa („uzyskano”, „obserwuje się”).
    - Dokumentuj: w dzienniku, co zostało do sprawdzenia albo czego nie umiałaś opisać.
    - **Ty:** piszesz sama, z zamkniętym starym tekstem.
    - **Czat:** po napisaniu sprawdzi fakty i liczby względem `podsumowanie.md`, wskaże niejasne zdania. Nie przepisuje akapitów za Ciebie.
    - **Sprawdź się:** czy każdy rysunek i każda tabela mają w tekście zdanie, co z nich wynika?

### sob 12.12: liczby i rysunki

- [ ] Tabele generowane z CSV
    - Jak: krótki skrypt zapisuje tabele w formacie LaTeX (np. `df.to_latex()`), a w Overleafie robisz `\input`. Liczby w pracy nie będą się wtedy rozjeżdżać z wynikami, nawet gdy dojdą nowe ziarna.
    - **Ty:** uruchamiasz skrypt i wstawiasz tabele w Overleafie.
    - **Czat:** napisze skrypt eksportu tabel do LaTeX-a.
- [ ] Rysunki PDF w Overleafie, podpisy, odwołania
    - Jak: podpis rysunku mówi, co na nim jest i na jakim zbiorze („Test, 1381 obrazów”). Każdy rysunek ma `\ref` w tekście.
    - **Ty:** wstawiasz rysunki i piszesz podpisy.
    - **Czat:** sprawdzi skompilowany PDF: podpisy, odwołania, numerację.
- [ ] Wyniki eksperymentu dodatkowego, jeśli zdążył

### ndz 13.12: wysyłka (kamień milowy)

- [ ] Przeczytaj rozdział raz na głos
- [ ] Wyślij „Wyniki” promotorowi (PDF), z prośbą o uwagi do 18.12
- [ ] **Ostatni dzień na nowe eksperymenty.** Od jutra tylko pisanie.

## Tydzień 4 (14–20.12): „Dyskusja”, „Dane”, „Metoda”

Cel tygodnia: trzy rozdziały napisane samodzielnie i wysłane promotorowi razem z poprawionymi „Wynikami”. Kolejność jest celowa: dyskusja, kiedy wyniki są świeże, a dane i metoda potem, bo to opis tego, co już dobrze znasz.

### pon 14.12 – wt 15.12: „Dyskusja”

- [ ] Konspekt dyskusji
    - Jak: pięć bloków: (1) odpowiedź na pytanie badawcze i hipotezę, precyzyjnie („w badanym zakresie i dla tych implementacji”); (2) dlaczego tak wyszło (I.6 w notatkach); (3) rozjazd walidacja–test i wybór modelu przy przesunięciu domen; (4) porównanie z literaturą (CSNet, Zhang 2024), z wyjaśnieniem różnic; (5) ograniczenia (lista z III.3 pkt 7).
    - Pojęcia: przesunięcie domen i wybór modelu (I.7, \[20\]), uczciwość porównania (III.3 pkt 3), wynik negatywny jako wynik (III.3 pkt 6).
    - **Ty:** układasz konspekt; wykorzystaj wiersz „Dyskusja” z „Mapy pisania” i pytania jury.
    - **Czat:** zagra recenzenta: zada pytania, na które dyskusja powinna odpowiedzieć.
    - **Sprawdź się:** jak jednym zdaniem odpowiesz na pytanie badawcze, nie twierdząc za dużo? Dlaczego nie wolno „poprawić” wyboru modelu po obejrzeniu testu?
- [ ] Pierwsza wersja „Dyskusji”
    - Jak: każde twierdzenie opiera się na konkretnej tabeli lub rysunku z „Wyników” (z odwołaniem) albo na źródle z bibliografii. Wykorzystaj pytania jury z 7.12.
    - Dokumentuj: w dzienniku, które twierdzenia są słabo poparte; to będą pytania na obronie.
    - **Ty:** piszesz sama.
    - **Czat:** sprawdzi, czy każde twierdzenie ma poparcie w wynikach albo w źródle, i wskaże zdania twierdzące za dużo.
    - **Sprawdź się:** czym różni się Twój podział od podziału w CSNet i dlaczego to nie znaczy, że CSNet zrobiło błąd?

### śr 16.12 – czw 17.12: „Dane”

- [ ] Przeczytaj artykuł o GWHD 2021 jeszcze raz (pod kątem domen i podziału)
- [ ] Napisz rozdział od nowa
    - Jak: źródło i wersja danych, tabela liczb kontrolnych, podział i domeny (tabela rozkładu gęstości walidacja/test), adnotacje i ich korekty, mapy gęstości (wzór z normalizacją przy krawędzi i sumowanie 8×8), augmentacja (trzy profile), grupy liczby kłosów.
    - Dokumentuj: rozbieżności między starym tekstem a kodem (np. stary opis augmentacji z wycinkiem 512, który już nie obowiązuje).
    - Pojęcia: jądro Gaussa, normalizacja przy krawędzi, sum pooling, wybór σ (I.2, I.3).
    - Wykorzystaj wiersz „Dane” z „Mapy pisania”, szczególnie uzasadnienie oficjalnego podziału: w zastosowaniu (zawody, wdrożenie) model zawsze trafia na pole, którego wcześniej nie widział.
    - Sprawdź w kodzie, że normalizacja jądra przy krawędzi i sumowanie 8×8 działają tak, jak je opisujesz (asercja sumy).
    - **Ty:** piszesz sama.
    - **Czat:** porówna opis z kodem, jeśli go wyślesz, i sprawdzi liczby kontrolne.
    - **Sprawdź się:** dlaczego jądro geometrycznie adaptacyjne nie pasuje do GWHD? Co by się stało z sumą mapy bez normalizacji przy krawędzi?
    - Wyjaśnij prostym językiem jądro Gaussa i mapy gęstości (promotor o to pytał), z rysunkiem trzech paneli z soboty 28.11. W „Wynikach” tak samo „nasycenie”, z wykresem rozrzutu.

### pt 18.12 – sob 19.12: „Metoda”

- [ ] Napisz rozdział od nowa
    - Jak: organizacja potoku (schemat z notatek II.1), CSRNet (architektura, listing, pole recepcyjne), trening (tabela ustawień i uzasadnienia), protokół eksperymentów, ewaluacja i metryki, **YOLO** (teraz jest tylko TODO: wersja, tryb NMS, próg pewności z walidacji, augmentacje, ziarna), testy poprawności, dostępność kodu.
    - Dokumentuj: wersje bibliotek z Colaba i PLGrid (TODO w obecnym tekście).
    - Pojęcia: splot rozszerzony, pole recepcyjne, MSE i skalowanie map, Adam, harmonogram cosinusowy (I.4, I.5, II.6).
    - Wykorzystaj wiersz „Metoda” z „Mapy pisania”. Dodaj podrozdział o powtarzalności według listy z notatek (III.2): wersja danych, hiperparametry i sposób ich wyboru, łączna liczba treningów, ziarna, sprzęt i czas, repozytorium i commit, reguła wyboru modelu.
    - **Ty:** piszesz sama; wersje bibliotek odczytujesz z Colaba i PLGrid (`pip freeze`).
    - **Czat:** sprawdzi opis YOLO i CSRNet względem Twojej konfiguracji i listingu.
    - **Sprawdź się:** po co mnożnik ×100 w mapie? Ile wynosi pole recepcyjne CSRNet? Jak działa blokada testu?
- [ ] Wprowadź uwagi promotora do „Wyników” (jeśli przyszły)
- [ ] Lektura: Kapoor i Narayanan \[21\], taksonomia przecieków danych
    - Po co: do akapitu o tym, jak uniknęłaś przecieku (podział, blokada testu, progi grup z treningu).

### ndz 20.12: wysyłka (kamień milowy)

- [ ] Spójność między rozdziałami: te same nazwy wariantów, te same liczby, te same oznaczenia (np. λ dla skali, s dla mnożnika mapy)
- [ ] Wyślij promotorowi „Dane”, „Metodę”, „Wyniki” i „Dyskusję” (PDF), z prośbą o uwagi do 28.12

## Tygodnie 5–6 (21–31.12): wstęp, literatura, domknięcie i oddanie

Cel: pełna praca w Twoim języku, formalnie czysta, oddana 31.12, czyli dzień przed terminem. Wstęp i podsumowanie piszesz na końcu, bo dopiero teraz wiesz, co naprawdę wyszło.

### pon 21.12 – wt 22.12: „Podstawy i przegląd literatury”

- [ ] Przeczytaj MCNN \[2\] (sekcja o jądrze adaptacyjnym) i przejrzyj ponownie Lempitsky'ego i CSRNet, jeśli jeszcze nie
- [ ] Napisz rozdział od nowa
    - Jak: ułóż go wokół pytań, a nie listy prac (I.8 w notatkach): paradygmaty zliczania → co wiadomo o porównaniu detekcji i gęstości → liczenie kłosów i GWHD → typowe błędy metodyczne → czego brakuje (tu wchodzi Twoja praca).
    - Dokumentuj: każde źródło, które cytujesz, faktycznie otworzyłaś i sprawdziłaś, co mówi. Zaznacz w dzienniku te, których nie czytałaś; albo je przeczytaj, albo usuń.
    - Pojęcia: detekcja vs regresja vs gęstość vs punkty (I.1), NMS (I.6), przeciek danych (III.1).
    - Wykorzystaj wiersz „Podstawy i literatura” z „Mapy pisania”.
    - **Ty:** piszesz sama i sprawdzasz każde cytowane źródło.
    - **Czat:** sprawdzi, czy opis prac zgadza się z ich treścią, i pomoże znaleźć brakujące źródło.
    - **Sprawdź się:** jakiej luki w literaturze dotyczy Twoja praca? Dlaczego NMS może zaniżać liczbę obiektów?

### śr 23.12: wstęp, podsumowanie, streszczenia

- [ ] „Podsumowanie”: cel → co zrobiono → główne wnioski z liczbami → wkład własny → dalsze kierunki (drony, inne straty, inne uprawy). Usuń tekst z szablonu („Cel 1”, „baza nagrań”).
- [ ] „Wstęp”: popraw tak, żeby obiecywał dokładnie to, co jest w pracy (zdania „Eksperymenty przeprowadzono…” i „Na podstawie wyników zaproponowano…” czekały na potwierdzenie)
- [ ] Streszczenie PL i EN, słowa kluczowe
    - Jak: możesz zacząć od streszczenia z konferencji i dopisać główne wyniki.
    - **Ty:** piszesz streszczenie PL; **czat** sprawdzi wersję angielską i limity znaków.

### czw 24.12 – sob 26.12: święta

- [ ] Bufor na to, co się przesunęło. Jeśli wszystko jest na czas: wolne, ewentualnie jedno czytanie wydruku z ołówkiem.

### ndz 27.12: porządki formalne

- [ ] Pozostałości szablonu: `60_appendix.tex` (kod do etykietowania nagrań mowy), pole `\setMajor` (było „Analityka śledcza”), wszystkie przykładowe treści
- [ ] Wszystkie `TODO` w źródłach: adres repozytorium, hash commita, wersje bibliotek
    - Jak: w Overleafie wyszukaj „TODO”; ma zostać zero wyników.
    - **Czat:** jeśli wyślesz ZIP z Overleafa, wypisze wszystkie TODO, pozostałości szablonu i niecytowane pozycje bibliografii.
- [ ] Podziękowanie za infrastrukturę PLGrid (wymagana formuła)
- [ ] Bibliografia: każda pozycja cytowana w tekście i każda kompletna (autorzy, tytuł, miejsce wydania, rok, DOI); brak duplikatów

### pon 28.12: uwagi promotora

- [ ] Wprowadź uwagi do wszystkich rozdziałów
    - Dokumentuj: lista uwag i jak je uwzględniłaś; przy tych, których nie uwzględniłaś, krótkie uzasadnienie.
    - **Ty:** decydujesz, które uwagi przyjmujesz.
    - **Czat:** pomoże zrozumieć niejasną uwagę i sformułować odpowiedź do promotora.

### wt 29.12: czytanie całości (kamień milowy 30.12)

- [ ] Przeczytaj pracę od pierwszej do ostatniej strony, w PDF albo na wydruku
    - Jak: sprawdzasz: czy każdy rozdział wynika z poprzedniego, czy liczby są te same wszędzie, czy każdy rysunek i tabela są przywołane w tekście, czy nie ma zdań, które brzmią nie jak Ty.
    - **Ty:** czytasz całość sama, z ołówkiem.
    - **Czat:** przeczyta PDF jako recenzent i sprawdzi spójność liczb między rozdziałami.
    - **Sprawdź się:** czy umiesz bez pracy w ręku odpowiedzieć na pytania kontrolne z tabeli „Pojęcia”?
- [ ] Korekta językowa (np. LanguageTool), sprawdzenie twardych spacji przed jednoliterowymi słowami

### śr 30.12: wymagania formalne

- [ ] Sprawdź procedurę oddania na wydziale: system (np. APD), oświadczenia, format pliku, kontrola antyplagiatowa, czy pracę do recenzenta przekazuje promotor, czy Ty
    - Jak: najlepiej zapytaj w dziekanacie albo promotora już w tygodniu 4, nie 30.12.
    - **Ty:** pytasz w dziekanacie albo promotora (czat nie zna procedur Twojego wydziału).
- [ ] Deklaracja użycia narzędzi AI, jeśli wymagana
- [ ] Tag `oddanie` w repozytorium, jego hash w pracy

### czw 31.12: oddanie

- [ ] Ostatnia kompilacja, PDF
- [ ] Wysłanie / wgranie zgodnie z procedurą
- [ ] Kopie: PDF, źródła z Overleafa (ZIP), repozytorium

## Mapa pisania: co z notatek trafia do którego rozdziału

To, co w notatkach zaznaczyłaś na czerwono („ująć w pisaniu”), rozłożone na rozdziały. Przy pisaniu danego rozdziału otwórz tę tabelę i odpowiednie sekcje notatek, przeczytaj, zamknij i pisz własnymi słowami.

| Rozdział (kiedy)                 | Co musi się w nim znaleźć                                                                                                                                                                                                                                                                                                                                                                          | Notatki                 |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| Wstęp (23.12)                    | hipoteza robocza i jej sens: wybór paradygmatu to kompromis między tym, ile informacji wymagasz od modelu, a tym, jak radzi sobie w trudnych warunkach; wkład: kontrolowane porównanie i analiza błędów według gęstości                                                                                                                                                                            | I.1, I.8                |
| Podstawy i literatura (21–22.12) | dlaczego mapa gęstości działa (nakładanie się obiektów, gęsty sygnał uczenia); jak działa NMS i dlaczego zaniża przy zasłanianiu; Gauss jako konwencja krytykowana przez nowsze prace (DM-Count, Bayesian Loss); przegląd ułożony wokół pytań, ostatni akapit = czego brakuje                                                                                                                      | I.1, I.2, I.3, I.6, I.8 |
| Dane (16–17.12)                  | **dlaczego oficjalny podział z nowymi polami:** w praktyce (np. na zawodach albo przy wdrożeniu) model zawsze trafia na pole, którego wcześniej nie widział; odniesienie do losowego podziału w CSNet (inne pytanie, nie błąd); konsekwencja: wynik mierzy też przenoszenie na nowe pola; asercje danych; dlaczego nie jądro adaptacyjne (jedno zdanie); uzasadnienie σ i brak analizy wrażliwości | I.3, I.7, II.2          |
| Metoda (18–19.12)                | wspólne wejście i wyjście obu metod jako warunek uczciwego porównania; dlaczego MSE (klasyczna wersja CSRNet, znana recenzentom); tabela ustawień treningu z uzasadnieniami; skryptowy kod i powtarzalność; blokada testu; statystyka: ziarna, bootstrap w parach, zależność zdjęć w domenie, bootstrap po domenach                                                                                | II.1, II.6, II.7, III.2 |
| Wyniki (10–12.12)                | kolejność z konspektu; wykres Blanda–Altmana; mechanizm „sufitu” i efekt augmentacji skali (29,5 → 12,3 na walidacji)                                                                                                                                                                                                                                                                              | I.6, I.7, III.4         |
| Dyskusja (14–15.12)              | odpowiedź na hipotezę z zakresem ważności; nierówne warunki (pretrening, wiek architektur, augmentacje, próg) i porównanie wyrównane; dlaczego nie wolno wybrać modelu na teście; rozbieżność z CSNet (losowy podział, 512×512); ograniczenia (lista z III.3 pkt 7, w tym Gauss i jedno σ)                                                                                                         | I.6, III.3              |
| Podsumowanie (23.12)             | dalsze prace: Bayesian Loss / DM-Count przy tej samej architekturze, zdjęcia z drona (mniejsze kłosy), inne uprawy                                                                                                                                                                                                                                                                                 | I.3, I.5                |

## Pojęcia do przepracowania

Pojęcia w kolejności, w jakiej będą potrzebne. Każde ma sekcję w [notatkach](https://claude.ai/artifact/RmudfuLo2c8NrAsi2YAEed) i pytanie kontrolne: jeśli umiesz na nie odpowiedzieć na głos w minutę, pojęcie jest przepracowane.

| Kiedy potrzebne | Pojęcie                                           | Notatki                              | Pytanie kontrolne                                                      |
| --------------- | ------------------------------------------------- | ------------------------------------ | ---------------------------------------------------------------------- |
| tydz. 1, pon    | baseline (trywialny punkt odniesienia)            | III.1                                | Po co liczyć błąd modelu, który zawsze zgaduje średnią?                |
| tydz. 1, pon    | MAE, RMSE, bias                                   | I.7                                  | Co znaczy RMSE dużo większe od MAE?                                    |
| tydz. 1, pon    | NMS, IoU, próg pewności                           | I.6                                  | Jak NMS może usunąć prawdziwy kłos?                                    |
| tydz. 1, pon    | głowica one-to-one, wnioskowanie bez NMS          | I.6                                  | Czym różni się tryb domyślny YOLO26 od `nms=False`?                    |
| tydz. 1, wt     | błąd względny (rMAE)                              | I.7                                  | Dlaczego MAE w grupie >54 nie jest porównywalne z MAE w ≤34?           |
| tydz. 1, wt     | wykres Blanda–Altmana, granice zgodności          | I.7                                  | Co oznacza chmura punktów opadająca w prawo?                           |
| tydz. 1, śr     | domena, przesunięcie domen                        | I.7                                  | Dlaczego walidacja nie przewiduje dobrze wyniku testowego w GWHD 2021? |
| tydz. 1, śr     | skala obiektów, augmentacja skali                 | I.6                                  | Skąd brał się „sufit” ok. 100 kłosów w modelu bazowym?                 |
| tydz. 1, czw    | bootstrap, przedział ufności                      | III.2                                | Co znaczy, że 95% przedział różnicy MAE nie obejmuje zera?             |
| tydz. 1, czw    | porównanie w parach, niezależność obserwacji      | III.2                                | Dlaczego bootstrap po domenach daje szersze przedziały?                |
| tydz. 1, czw    | GAME, znoszenie się błędów                        | I.2                                  | Model ma MAE = 0 na zdjęciu. Czy mapa jest dobra?                      |
| tydz. 1, pt     | SSH, SLURM, zadanie wsadowe, partycja             | (do doczytania: dokumentacja PLGrid) | Jak uruchomić trening, który trwa dłużej niż Twoja sesja?              |
| tydz. 1, sob    | regresja do średniej, MSE a średnia               | I.5                                  | Jak strata MSE może powodować zaniżanie w gęstych łanach?              |
| tydz. 1, sob    | kalibracja liniowa                                | III.3                                | Dlaczego próg pewności YOLO to też rodzaj kalibracji?                  |
| tydz. 1, ndz    | ablacja, „jedna zmiana naraz”                     | III.1                                | Czego nie wiesz, jeśli dwa warianty różnią się dwiema rzeczami?        |
| tydz. 2         | mapa gęstości, suma = liczba obiektów             | I.2                                  | Wyjaśnij mapę gęstości komuś spoza informatyki w 30 sekund.            |
| tydz. 2         | detekcja vs mapa gęstości vs regresja vs punkty   | I.1                                  | Kiedy detekcja jest lepszym wyborem nawet przy wielu obiektach?        |
| tydz. 3         | reguła wyboru modelu, przeciek przez test         | III.1, III.3                         | Dlaczego nie możesz teraz zmienić modelu głównego na lepszy na teście? |
| tydz. 3         | Bayesian Loss, DM-Count (jeśli eksperyment)       | I.5                                  | Co z MSE poprawia transport optymalny?                                 |
| tydz. 4         | wynik negatywny, zakres ważności wniosku          | III.3                                | Jak sformułować wniosek, żeby nie twierdzić za dużo?                   |
| tydz. 4         | jądro Gaussa, σ, normalizacja przy krawędzi       | I.3                                  | Co się stanie z sumą mapy bez normalizacji przy krawędzi?              |
| tydz. 4         | sum pooling 8×8                                   | I.3                                  | Dlaczego nie można zmniejszyć mapy zwykłym `resize`?                   |
| tydz. 4         | VGG-16, transfer learning, normalizacja ImageNet  | I.4                                  | Dlaczego zdjęcia pszenicy normalizujesz statystykami ImageNet?         |
| tydz. 4         | splot rozszerzony, pole recepcyjne                | I.4                                  | Ile wynosi pole recepcyjne CSRNet i co z tego wynika dla wycinka 256?  |
| tydz. 4         | Adam, harmonogram cosinusowy, skalowanie map ×100 | I.5, II.6                            | Po co mnożyć mapę referencyjną przez 100?                              |
| tydz. 5         | paradygmaty zliczania w literaturze, GWHD         | I.8                                  | Co nowego wnosi Twoja praca względem CSNet?                            |

Jeśli chcesz, mogę zrobić osobny dokument, w którym każde z tych pojęć jest rozpracowane od zera, z przykładem na Twoich danych i odpowiedzią na pytanie kontrolne. Największa luka względem notatek to SSH i SLURM, których tam nie ma.

## Ryzyka i plan B

Największe ryzyko to nie technika, tylko to, że eksperymenty zjedzą czas na pisanie. Dlatego plan ma twarde daty: analizy do 29.11, eksperymenty do 13.12.

| Ryzyko                                                             | Co wtedy                                                                                                                                                                                                           |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| PLGrid nie przychodzi 27.11                                        | Ziarna YOLO trenujesz w Colabie (po jednym dziennie, w tle). Referat i analizy nie zależą od PLGrid. Jeśli do 13.12 nie ma 3 ziaren YOLO, w pracy piszesz uczciwie „jedno/dwa ziarna” i dodajesz to do ograniczeń. |
| Nowe ziarna YOLO zmieniają obraz (np. `geom` przestaje być lepszy) | To dobrze: po to są ziarna. Aktualizujesz liczby (notebooki czytają CSV) i wnioski. Streszczenie referatu nie obiecuje żadnego wyniku.                                                                             |
| „Skąd zaniżanie” nie daje jednej odpowiedzi                        | Na slajdzie i w pracy: trzy hipotezy, co sprawdzono, które dane wspierają. To nadal jest analiza przyczyn.                                                                                                         |
| Analizy z tygodnia 1 się przeciągają                               | Kolejność ważności: baseline → błąd vs liczba kłosów → domeny → galeria → bootstrap → reszta. GAME i kalibracja mogą wypaść.                                                                                       |
| Promotor nie odpowiada na rozdziały                                | Nie czekasz: idziesz dalej według planu. Po tygodniu ciszy krótkie przypomnienie. Procedurę oddania sprawdzasz w dziekanacie, nie tylko u niego.                                                                   |
| Pisanie własnymi słowami idzie wolniej niż zakładane               | Priorytet przepisania: Wyniki i Dyskusja (to Twoje wyniki, recenzent będzie pytał) → Metoda → Dane → Wstęp → Literatura. Bufor: 24–26.12.                                                                          |
| Pokusa „jeszcze jednego eksperymentu” po 13.12                     | Zapisz pomysł w „dalszych kierunkach” i wróć do pisania. Każdy nowy wynik po 13.12 wymaga przepisania trzech rozdziałów.                                                                                           |
| Choroba albo kilka dni wypada                                      | Pierwsze tniesz: eksperyment dodatkowy, GAME, kalibrację, jedną próbę referatu. Nie tniesz: analiz bez GPU, pisania Wyników i Dyskusji, porządków formalnych.                                                      |
