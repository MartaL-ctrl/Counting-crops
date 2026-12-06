#!/bin/bash -l
# Jednorazowa ocena na OFICJALNYM zbiorze testowym (1382 zdjęcia) dla podanych modeli z $SCRATCH/counting-crops/outputs.
# Tylko ocena gotowych wag (bez treningu). Uruchamiać RAZ, po decyzjach podjętych na walidacji.
#
# Użycie (z katalogu z kodem, $CC/code):
#   sbatch -J test_all slurm/test.sh run1 run2 ...
# CSRNet / YOLO rozpoznawane po plikach (best.pt vs weights/best.pt). YOLO: próg pewności z walidacji
# (eval_validation/conf_threshold.json), niczego nie dobieramy na teście. Wyniki: outputs/<run>/eval_test/.
#
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --account=plguavreasearch-gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

[ "$#" -gt 0 ] || { echo "podaj nazwy modeli (foldery w outputs/)"; exit 1; }
CC="$SCRATCH/counting-crops"
DATA_ZIP="$CC/data/gwhd_2021.zip"
OUT="$CC/outputs"
YOLO_TEST="$CC/yolo_data_test"          # osobny katalog: zbiór YOLO z testem (tylko do mAP na teście)
export TORCH_HOME="$SCRATCH/torch-cache" YOLO_CONFIG_DIR="$SCRATCH/ultralytics-config" PIP_CACHE_DIR="$SCRATCH/pip-cache"

module load GCCcore/14.3.0 Python/3.13.5
source "$CC/venv/bin/activate"
set -uo pipefail                         # bez -e: błąd jednego modelu nie przerywa oceny pozostałych
cd "$CC/code"

COMMIT=$(git rev-parse --short HEAD)
[ -n "$(git status --porcelain --untracked-files=no)" ] && COMMIT="$COMMIT-zmiany_niezacommitowane"
echo "=== $(date '+%F %T') | zadanie $SLURM_JOB_ID na $(hostname) | commit $COMMIT"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# najpierw sprawdzenie wszystkich modeli, żeby nie zacząć oceny z literówką w nazwie
for RUN in "$@"; do
    if [ -f "$OUT/$RUN/weights/best.pt" ] || [ -f "$OUT/$RUN/model.pt" ]; then
        test -f "$OUT/$RUN/eval_validation/conf_threshold.json" || { echo "BRAK progu z walidacji: $RUN"; exit 1; }
    elif [ ! -f "$OUT/$RUN/best.pt" ]; then
        echo "BRAK modelu: $OUT/$RUN"; exit 1
    fi
    [ -d "$OUT/$RUN/eval_test" ] && { echo "UWAGA: $RUN ma już eval_test - pomijam całe zadanie, sprawdź listę"; exit 1; }
done

NEED_YOLO=0
for RUN in "$@"; do [ -f "$OUT/$RUN/weights/best.pt" ] && NEED_YOLO=1; done
if [ "$NEED_YOLO" = 1 ] && [ ! -f "$YOLO_TEST/data.yaml" ]; then
    python prepare_yolo.py --data-zip "$DATA_ZIP" --out "$YOLO_TEST" --allow-test || exit 1
fi

FAILED=()
for RUN in "$@"; do
    echo "=============================== $RUN | $(date '+%T')"
    if [ -f "$OUT/$RUN/model.pt" ]; then
        python -u evaluate_frcnn.py --weights "$OUT/$RUN/model.pt" --data-zip "$DATA_ZIP" --split test --allow-test \
            --threshold-from "$OUT/$RUN/eval_validation/conf_threshold.json" || FAILED+=("$RUN")
    elif [ -f "$OUT/$RUN/weights/best.pt" ]; then
        python -u evaluate_yolo.py --weights "$OUT/$RUN/weights/best.pt" --data-zip "$DATA_ZIP" --split test --allow-test \
            --threshold-from "$OUT/$RUN/eval_validation/conf_threshold.json" --map-data "$YOLO_TEST/data.yaml" || FAILED+=("$RUN")
    else
        python -u evaluate.py --checkpoint "$OUT/$RUN/best.pt" --data-zip "$DATA_ZIP" --split test --allow-test || FAILED+=("$RUN")
    fi
    [ -d "$OUT/$RUN/eval_test" ] && echo "$COMMIT | zadanie $SLURM_JOB_ID | $(date '+%F %T')" > "$OUT/$RUN/eval_test/test_info.txt"
done
echo "=== $(date '+%F %T') | koniec | nieudane: ${FAILED[*]:-brak}"
