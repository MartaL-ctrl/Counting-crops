# Ściąga wyniki jednego treningu z Atheny na laptopa (do outputs\<run>), bez last.pt (duży, niepotrzebny do analiz).
# Laptop (i Dysk Google) to stałe miejsce wyników: $SCRATCH na Athenie kasuje pliki starsze niż 30 dni.
#
# Użycie (PowerShell na laptopie, w katalogu repozytorium):
#   .\slurm\pobierz_wyniki.ps1 -Run csrnet_geom_scale_cosine_ep120_seed43
#   .\slurm\pobierz_wyniki.ps1 -Run yolo26m_default_seed43 -Login <login_plg>
# Hasło do Atheny może być potrzebne dwa razy (spakowanie na Athenie, potem pobranie).

param(
    [Parameter(Mandatory = $true)][string]$Run,
    [string]$Login = $env:PLG_LOGIN,
    # pełna ścieżka $SCRATCH na Athenie (sprawdź tam: echo $SCRATCH); domyślnie wg dokumentacji Cyfronetu
    [string]$Scratch = ""
)
$ErrorActionPreference = "Stop"
if (-not $Login) { throw "podaj -Login <login_plg> albo ustaw raz: `$env:PLG_LOGIN = '<login_plg>'" }
$Root = Split-Path -Parent $PSScriptRoot
$Dest = Join-Path $Root "outputs"
if (Test-Path (Join-Path $Dest $Run)) { throw "outputs\$Run już istnieje - nie nadpisuję. Zmień nazwę starego folderu albo usuń go ręcznie." }

if (-not $Scratch) { $Scratch = "/net/tscratch/people/$Login" }
$host_ = "$Login@athena.cyfronet.pl"
$tgz = "$Run.tgz"
# 1) na Athenie: spakuj katalog wyników bez last.pt (ścieżka $SCRATCH rozwija się po stronie Atheny)
ssh $host_ "cd `$SCRATCH/counting-crops/outputs && tar czf `$SCRATCH/counting-crops/$tgz --exclude=last.pt --exclude=weights/last.pt $Run && ls -lh `$SCRATCH/counting-crops/$tgz"
# 2) pobierz paczkę i rozpakuj lokalnie (tar jest wbudowany w Windows 10)
scp "${host_}:$Scratch/counting-crops/$tgz" (Join-Path $Dest $tgz)
tar -xzf (Join-Path $Dest $tgz) -C $Dest
Remove-Item (Join-Path $Dest $tgz)
Write-Host "Pobrano: outputs\$Run"
