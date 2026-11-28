# PLGrid (klaster Athena, Cyfronet): instrukcja od nowa

Wersja z 2026-11-28, przy założeniu, że na Athenie jest **mało stałego miejsca**: przydział grantu obejmuje tylko
godziny GPU, katalog grupy ma prawdopodobnie mały limit, a `$HOME` jest mały.
Fakty o klastrze z dokumentacji Cyfronetu: https://docs.hpc.cyfronet.pl/supercomputers/athena/,
https://docs.hpc.cyfronet.pl/environment/storage, https://docs.hpc.cyfronet.pl/environment/batch-system/accounts-and-grants/.

Oznaczenia: **[laptop]** = PowerShell na laptopie, **[login]** = Athena, węzeł logowania (`login01`),
**[GPU]** = Athena, węzeł obliczeniowy (np. `t0005`, po `srun`).

---

## 0. Pojęcia

- **SSH**: szyfrowane połączenie z terminalem innego komputera. `ssh login@athena.cyfronet.pl` daje Ci
  wiersz poleceń na Athenie, a `scp` kopiuje pliki tym samym kanałem.
- **SLURM**: system kolejkowy klastra. Nie uruchamiasz programu sama, tylko zgłaszasz, czego potrzebujesz
  (GPU, pamięć, czas). SLURM czeka, aż zasoby będą wolne, i uruchamia zadanie na jednym z węzłów obliczeniowych.
- **Zadanie wsadowe** (batch job): skrypt wysłany komendą `sbatch`, który działa sam, bez Twojego terminala.
  Możesz się wylogować, a wynik i log zostaną zapisane do plików. Przeciwieństwo: sesja interaktywna (`srun --pty`),
  w której piszesz komendy na żywo, np. do instalacji środowiska.
- **Partycja**: grupa węzłów z tym samym sprzętem i limitami. Na Athenie: `plgrid-gpu-a100` (karty A100 40 GB,
  maks. 48 h na zadanie).
- **Grant obliczeniowy**: przydział zasobów na projekt. U nas `plguavreasearch`: 5000 godzin GPU do 24.11.2027.
  Każde zadanie „płaci” z grantu przez konto `plguavreasearch-gpu-a100` (opcja `-A` / `--account`).
  1 h zadania z 1 GPU = 1 godzina GPU.
- **Węzeł logowania vs obliczeniowy**: na `login01` są wszyscy użytkownicy naraz. Służy do edycji, kopiowania
  i wysyłania zadań, nie ma GPU i nie wolno na nim liczyć. Węzły obliczeniowe z GPU przydziela SLURM.

## 1. Gdzie co trzymamy

| co                                                                                 | gdzie                                           | dlaczego                                                                                        |
| ---------------------------------------------------------------------------------- | ----------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| kod, środowisko Pythona, dane (ZIP 10 GB), dane YOLO (ok. 10 GB), wyniki w trakcie | `$SCRATCH/counting-crops/` (zmienna `$CC`)      | dużo miejsca i szybki dysk; wszystko da się odtworzyć skryptami                                 |
| **wyniki na stałe**                                                                | **laptop** (`outputs/`) + Dysk Google           | `$SCRATCH` kasuje pliki starsze niż 30 dni                                                      |
| tylko `.bashrc`                                                                    | `$HOME`                                         | mały limit miejsca i liczby plików                                                              |
| nic (na razie)                                                                     | katalog grupy `$PLG_GROUPS_STORAGE/plgguavteam` | limit niejasny (patrz krok 2); jeśli grant dostanie przydział dysku, można tam przenieść wyniki |

Laptop zostaje Twoją „bazą”. Na Athenie liczymy, a po każdym zadaniu ściągasz katalog wyników skryptem
`slurm/pobierz_wyniki.ps1` (krok 7). Na Athenę wysyłasz tylko kod (przez GitHub). Dane pobiera sama Athena
z Zenodo, bo jej łącze jest szybsze niż wysyłanie z laptopa (2,3 MB/s, ponad godzina).

30 dni na `$SCRATCH` wystarcza na eksperymenty do 13.12. Gdyby coś zniknęło, ZIP pobierzesz ponownie
w kilka minut, a środowisko odtworzysz skryptem `slurm/setup_env.sh`.

## 2. Sprzątanie po pierwszej próbie (jednorazowo)

**[login]** Przy pierwszej próbie w katalogu grupy zostały niepełny ZIP i niepełny venv, które zajmują limit.
Najpierw sprawdź, co tam jest i ile zajmuje:

```bash
hpc-fs                                              # limity i zajętość wszystkich przestrzeni (tylko na login01)
du -sh $PLG_GROUPS_STORAGE/plgguavteam/$(whoami)/counting-crops/*
```

Jeśli to tylko `code`, `data` (niepełny ZIP) i `venv` z poprzedniej próby, usuń je (to Twoje pliki, nic więcej):

```bash
rm -rf $PLG_GROUPS_STORAGE/plgguavteam/$(whoami)/counting-crops
sed -i '/export PROJ=/d' ~/.bashrc                  # stara zmienna PROJ nie będzie już potrzebna
```

## 3. Katalog projektu, kod i dane

**[login]**

```bash
echo 'export CC=$SCRATCH/counting-crops' >> ~/.bashrc
echo 'export PIP_CACHE_DIR=$SCRATCH/pip-cache TORCH_HOME=$SCRATCH/torch-cache YOLO_CONFIG_DIR=$SCRATCH/ultralytics-config' >> ~/.bashrc
source ~/.bashrc
echo $SCRATCH $CC                                   # zanotuj pełną ścieżkę $SCRATCH (potrzebna w kroku 7)

mkdir -p $CC/data $CC/outputs
git clone https://github.com/MartaL-ctrl/Counting-crops.git $CC/code
mkdir -p $CC/code/logs                              # tu SLURM zapisze logi zadań

cd $CC/data
wget -c -O gwhd_2021.zip "https://zenodo.org/records/5092309/files/gwhd_2021.zip?download=1"
md5sum gwhd_2021.zip                                # musi być 22b4b542c9ae7e056d7fcdeae9ecaed5
```

`-c` pozwala wznowić przerwane pobieranie: wystarczy wpisać tę samą komendę jeszcze raz.

## 4. Środowisko Pythona (jednorazowo, ok. 15 min)

pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

1. **[laptop]** Na https://pytorch.org/get-started/previous-versions/ znajdź **v2.14.1** → Linux, pip,
   **CUDA 13.0** (sterownik Atheny obsługuje CUDA do 13.2, więc wersja jak w Colabie, `2.14.1+cu130`, zadziała).
   Skopiuj argumenty komendy **bez** `pip install` i bez `torchaudio`, np. w stylu
   `torch==2.14.1 torchvision==<wersja> --index-url <adres ze strony>`.
2. **[login]** Zapisz je do pliku (pojedyncze cudzysłowy, w środku wklejony tekst):
    ```bash
    echo 'torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130' > $CC/code/slurm/torch_pip.txt
    ```
3. **[login → GPU]** Krótka sesja na węźle z GPU (zużywa godziny grantu, więc po instalacji od razu `exit`):
    ```bash
    srun -p plgrid-gpu-a100 -A plguavreasearch-gpu-a100 --gres=gpu:1 --cpus-per-task=16 --mem=120G --time=01:00:00 --pty /bin/bash -l
    cd $CC/code && bash slurm/setup_env.sh
    exit
    ```
    Skrypt ładuje moduły (`GCCcore/14.3.0`, `Python/3.13.5`), zakłada venv w `$CC/venv` i instaluje PyTorch
    z Twojej linii, `requirements.txt` oraz `ultralytics==8.4.215`. Pobiera też z góry wagi wstępne
    (VGG16, yolo26m.pt) i zapisuje wersje bibliotek do `env_plgrid.txt` i `env_plgrid_modules.txt`.
    Na końcu ma wypisać `2.14.1+cu130 True NVIDIA A100-SXM4-40GB`.

## 5. Zadanie testowe

**[login]** Mały trening (32 obrazy, 10 epok) i ocena walidacyjna jako zadanie wsadowe, limit 1 h:

```bash
cd $CC/code
sbatch -J test_smoke --time=01:00:00 slurm/train.sh configs/colab_smoke.yaml
squeue -u $USER                                     # stan: PD = czeka w kolejce, R = działa; pusto = skończone
tail -f logs/test_smoke-<numer_zadania>.out         # log na żywo (wyjście: Ctrl+C, zadanie liczy się dalej)
ls $CC/outputs/colab_smoke                          # checkpointy, history.csv, eval_validation/
```

Zadanie działa, jeśli log kończy się linią `=== ... koniec | wyniki: ...`. Anulowanie zadania: `scancel <numer>`.

## 6. Prawdziwe treningi

**[laptop]** Nowa konfiguracja (np. kolejne ziarno) → commit + push. **[login]** Potem:

```bash
cd $CC/code && git pull
sbatch -J <krótka_nazwa> slurm/train.sh configs/<plik>.yaml
```

`slurm/train.sh`:

- podmienia ścieżki z konfiguracji Colaba na `$CC/...` (użyta konfiguracja trafia do `$CC/runtime_configs/`);
- zapisuje commit i numer zadania obok wyników (`git_commit.txt`, `slurm_info.txt`);
- rozpoznaje CSRNet albo YOLO;
- wznawia od `last.pt`, jeśli zadanie trzeba wysłać ponownie;
- po treningu robi ocenę **tylko na walidacji**.

Limit 24 h na zadanie (partycja pozwala na 48 h). Na A100 120 epok CSRNet powinno się zmieścić, a gdyby nie,
wysyłasz to samo polecenie jeszcze raz i trening się wznowi.

## 7. Wyniki na laptop

**[laptop]** (w katalogu repozytorium; ścieżkę `$SCRATCH` bierzesz z kroku 3):

```powershell
$env:PLG_LOGIN = "<login_plg>"
.\slurm\pobierz_wyniki.ps1 -Run <run_name> -Scratch <pełna ścieżka $SCRATCH>
```

Skrypt pakuje na Athenie katalog wyników bez `last.pt`, pobiera go do `outputs\<run_name>` i rozpakowuje.
Nie nadpisuje istniejących folderów. Potem skopiuj folder także na Dysk Google.

## 8. Dokumentacja do pracy

| co                           | skąd / komenda                                                                                      | po co                                          |
| ---------------------------- | --------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| klaster, partycja, GPU       | Athena, `plgrid-gpu-a100`; GPU i sterownik z `nvidia-smi` (zapisują się też w logu każdego zadania) | „Metoda”: sprzęt; różnica względem Colaba (T4) |
| grant i konto                | `hpc-grants` (nazwa `plguavreasearch`, konto `plguavreasearch-gpu-a100`, 5000 h)                    | dziennik; numer grantu do podziękowania        |
| numer grantu (`PLG/2026/…`)  | Portal PLGrid → Twoje granty → szczegóły grantu (`hpc-grants` pokazuje tylko nazwę)                 | formuła podziękowania                          |
| wersje bibliotek             | `env_plgrid.txt` (pip freeze) i `env_plgrid_modules.txt` (Python i moduły) z `setup_env.sh`         | powtarzalność; „Metoda”                        |
| commit kodu każdego treningu | `outputs/<run>/git_commit.txt` (zapisuje `train.sh`)                                                | który kod dał który wynik                      |
| czas treningu                | `history.csv` (`epoch_time_s`) albo `sacct -j <numer> --format=JobID,Elapsed`                       | „Metoda”: koszt obliczeń                       |
| podziękowanie dla PLGrid     | patrz niżej                                                                                         | wymagane przy publikacji wyników z PLGrid      |

**Podziękowanie:** wymaganej formuły nie udało się odczytać ze stron PLGrid (dokumentacja nie otwierała się
automatycznie). Spotykana w publikacjach wersja angielska (do potwierdzenia w Portalu PLGrid albo w
https://guide.plgrid.pl/ przed wpisaniem do pracy):

> We gratefully acknowledge Polish high-performance computing infrastructure PLGrid (HPC Center: ACK Cyfronet AGH)
> for providing computer facilities and support within computational grant no. PLG/2026/<numer>.

Pracę piszesz po polsku, więc sprawdź, czy PLGrid podaje też oficjalną wersję polską. Jeśli nie, użyj angielskiej
albo zapytaj Helpdesk PLGrid.

Śledzenie zadań na Athenie

squeue -u $USER
Pokazuje zadania w kolejce: PD = czeka, R = działa, kolumna TIME = jak długo. Gdy zadanie zniknie z listy, znaczy, że się skończyło (dobrze albo z błędem).

ls -t $CC/code/logs | head
tail -f $CC/code/logs/yolo_default_s43-<numer>.out
Pierwsza komenda pokazuje nazwy najnowszych logów. Druga śledzi log na żywo: widać pasek postępu epok YOLO. Wyjście przez Ctrl+C, zadanie liczy się dalej.

Szybki podgląd wszystkich trzech naraz, bez śledzenia:

for f in $CC/code/logs/yolo_*.out; do echo "== $f"; tail -n 2 "$f"; done
Ile epok już zrobiło każde zadanie (wiersze w results.csv minus nagłówek):

for r in yolo26m_default_seed43 yolo26m_default_seed44 yolo26m_geom_seed44; do echo "$r: $(( $(wc -l < $CC/outputs/$r/results.csv 2>/dev/null || echo 1) - 1 )) epok"; done
Po zakończeniu sprawdź, czy wszystko przeszło:

sacct -u $USER --starttime today --format=JobID,JobName%20,State,Elapsed
COMPLETED = gotowe, można pobierać. FAILED albo TIMEOUT = wklej mi koniec logu. Gotowe zadanie ma też w logu ostatnią linię === ... koniec | wyniki: ....
