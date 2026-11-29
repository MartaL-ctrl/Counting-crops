# Ściąga z Atheny tylko podfoldery eval_test/ podanych modeli (po jednorazowej ocenie testowej, slurm/test.sh)
# do istniejących folderów outputs\<run>\. Niczego nie nadpisuje: jeśli lokalnie jest już outputs\<run>\eval_test, przerywa.
#
# Użycie (PowerShell na laptopie, w katalogu repozytorium):
#   .\slurm\pobierz_eval_test.ps1 -Runs yolov8m_default,yolov8m_geom
param(
    [Parameter(Mandatory = $true)][string[]]$Runs,
    [string]$Login = $env:PLG_LOGIN,
    [string]$Scratch = ""
)
$ErrorActionPreference = "Stop"
if (-not $Login) { throw "podaj -Login <login_plg> albo ustaw raz: `$env:PLG_LOGIN = '<login_plg>'" }
$Root = Split-Path -Parent $PSScriptRoot
$Dest = Join-Path $Root "outputs"
foreach ($r in $Runs) {
    if (-not (Test-Path (Join-Path $Dest $r))) { throw "brak lokalnego folderu outputs\$r - najpierw pobierz model (pobierz_wyniki.ps1)" }
    if (Test-Path (Join-Path $Dest "$r\eval_test")) { throw "outputs\$r\eval_test już istnieje - nie nadpisuję" }
}
if (-not $Scratch) { $Scratch = "/net/tscratch/people/$Login" }
$host_ = "$Login@athena.cyfronet.pl"
$list = ($Runs | ForEach-Object { "$_/eval_test" }) -join " "
$tgz = "eval_test_pobranie.tgz"
ssh $host_ "cd `$SCRATCH/counting-crops/outputs && tar czf `$SCRATCH/counting-crops/$tgz $list && ls -lh `$SCRATCH/counting-crops/$tgz"
scp "${host_}:$Scratch/counting-crops/$tgz" (Join-Path $Dest $tgz)
tar -xzf (Join-Path $Dest $tgz) -C $Dest
Remove-Item (Join-Path $Dest $tgz)
foreach ($r in $Runs) { Write-Host "pobrano: outputs\$r\eval_test" }
