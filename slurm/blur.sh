#!/bin/bash -l
# Test rozmycia walidacji (blur_test.py) dla podanych modeli z $SCRATCH/counting-crops/outputs, na A100.
# Tylko walidacja, bez treningu i bez zbioru testowego. Wyniki: $SCRATCH/counting-crops/results/rozmycie/<run>_sigma<σ>.csv
# (istniejące pliki są pomijane, więc po przerwaniu wystarczy wysłać zadanie ponownie).
#
# Użycie (z katalogu z kodem, $CC/code):
#   sbatch -J blur_B slurm/blur.sh run1 run2 ...
#
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --account=plguavreasearch-gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

[ "$#" -gt 0 ] || { echo "podaj nazwy modeli (foldery w outputs/)"; exit 1; }
CC="$SCRATCH/counting-crops"
export TORCH_HOME="$SCRATCH/torch-cache" YOLO_CONFIG_DIR="$SCRATCH/ultralytics-config" PIP_CACHE_DIR="$SCRATCH/pip-cache"
module load GCCcore/14.3.0 Python/3.13.5
source "$CC/venv/bin/activate"
set -euo pipefail
cd "$CC/code"
echo "=== $(date '+%F %T') | zadanie $SLURM_JOB_ID na $(hostname) | commit $(git rev-parse --short HEAD)"
python -u blur_test.py --runs "$@" --sigmas 0 1 2 3 4 --outputs "$CC/outputs" --data-zip "$CC/data/gwhd_2021.zip" \
    --out "$CC/results/rozmycie"
echo "=== $(date '+%F %T') | koniec"
