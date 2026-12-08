#!/bin/bash -l
# Symulacja zdjęć z drona (drone_test.py): predykcje na pomniejszonych zdjęciach (×1, ×2, ×3, ×4), bez treningu, na A100.
# Analiza uzupełniająca (post hoc). Wyniki: $SCRATCH/counting-crops/results/dron/<run>_<split>_f<f>.csv
# (istniejące pliki są pomijane, więc po przerwaniu wystarczy wysłać zadanie ponownie).
#
# Użycie (z katalogu z kodem, $CC/code):
#   sbatch -J dron slurm/drone.sh test run1 run2 ...      # pierwszy argument: test albo validation
#
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --account=plguavreasearch-gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

[ "$#" -gt 1 ] || { echo "podaj podział (test|validation) i nazwy modeli (foldery w outputs/)"; exit 1; }
SPLIT="$1"; shift
CC="$SCRATCH/counting-crops"
export TORCH_HOME="$SCRATCH/torch-cache" YOLO_CONFIG_DIR="$SCRATCH/ultralytics-config" PIP_CACHE_DIR="$SCRATCH/pip-cache"
module load GCCcore/14.3.0 Python/3.13.5
source "$CC/venv/bin/activate"
set -euo pipefail
cd "$CC/code"
echo "=== $(date '+%F %T') | zadanie $SLURM_JOB_ID na $(hostname) | commit $(git rev-parse --short HEAD)"
python -u drone_test.py --runs "$@" --factors 1 2 3 4 --split "$SPLIT" --outputs "$CC/outputs" \
    --data-zip "$CC/data/gwhd_2021.zip" --out "$CC/results/dron"
echo "=== $(date '+%F %T') | koniec"
