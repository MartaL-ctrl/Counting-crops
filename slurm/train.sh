#!/bin/bash -l
# Uniwersalne zadanie treningowe na Athenie (PLGrid): CSRNet albo YOLO, rozpoznawane po konfiguracji.
#
# Użycie (z katalogu z kodem, $CC/code):
#   sbatch -J <nazwa> slurm/train.sh configs/<plik>.yaml
#   np. sbatch -J csrnet_geom_scale_cosine_ep120_s43 slurm/train.sh configs/colab_csrnet_geom_scale_cosine_ep120_seed43.yaml
#
# Konfiguracje są te same co w Colabie. Ścieżki /content/... (dane, wyniki) zamieniane są na ścieżki
# w $SCRATCH; użyta konfiguracja zapisuje się obok wyników.
# Po treningu: ocena na WALIDACJI (nigdy na teście - test uruchamiamy ręcznie, raz, po decyzji).
#
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --account=plguavreasearch-gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

CONFIG="${1:?podaj plik konfiguracyjny, np. configs/colab_csrnet_geom_scale_cosine.yaml}"
CC="$SCRATCH/counting-crops"            # wszystko projektu na $SCRATCH (mało stałego miejsca na Athenie)
DATA_ZIP="$CC/data/gwhd_2021.zip"
OUT="$CC/outputs"
YOLO_DATA="$CC/yolo_data"

# pamięci podręczne (wagi wstępne VGG16 / YOLO, czcionki Ultralytics) poza małym $HOME
export TORCH_HOME="$SCRATCH/torch-cache" YOLO_CONFIG_DIR="$SCRATCH/ultralytics-config" PIP_CACHE_DIR="$SCRATCH/pip-cache"

module load GCCcore/14.3.0 Python/3.13.5
source "$CC/venv/bin/activate"
set -euo pipefail                        # dopiero po module/venv (ich skrypty nie lubią -u)
cd "$CC/code"

echo "=== $(date '+%F %T') | zadanie $SLURM_JOB_ID na $(hostname) | konfiguracja $CONFIG"
COMMIT=$(git rev-parse --short HEAD)
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    COMMIT="$COMMIT-zmiany_niezacommitowane"     # kod na Athenie różni się od commita - wynik trudniej odtworzyć
    echo "UWAGA: niezacommitowane zmiany w kodzie na Athenie:"; git status --short --untracked-files=no
fi
echo "commit: $COMMIT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
test -f "$DATA_ZIP" || { echo "brak $DATA_ZIP - najpierw pobierz dane (docs/plgrid.md, krok 3)"; exit 1; }

# konfiguracja z podmienionymi ścieżkami (reszta bez zmian)
mkdir -p "$CC/runtime_configs" "$OUT"
RT="$CC/runtime_configs/$(basename "$CONFIG")"
python - "$CONFIG" "$RT" "$DATA_ZIP" "$OUT" "$YOLO_DATA" <<'EOF'
import sys, yaml
src, dst, data_zip, out, yolo = sys.argv[1:]
cfg = yaml.safe_load(open(src, encoding="utf-8"))
cfg["data_zip"], cfg["output_dir"] = data_zip, out
if "yolo_data_dir" in cfg:
    cfg["yolo_data_dir"] = yolo
yaml.safe_dump(cfg, open(dst, "w", encoding="utf-8"), sort_keys=False, allow_unicode=True)
print("konfiguracja:", dst, "| run_name:", cfg["run_name"])
EOF
RUN=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run_name'])" "$RT")
RUN_DIR="$OUT/$RUN"
mkdir -p "$RUN_DIR"
echo "$COMMIT" > "$RUN_DIR/git_commit.txt"
echo "slurm_job_id: $SLURM_JOB_ID, host: $(hostname)" > "$RUN_DIR/slurm_info.txt"

if grep -q "^model: fasterrcnn" "$RT"; then
    # ---------------- Faster R-CNN (torchvision; eksperyment uzupełniający B8) ----------------
    python -u train_frcnn.py --config "$RT"           # sam wznawia od last.pt
    python -u evaluate_frcnn.py --weights "$RUN_DIR/model.pt" --data-zip "$DATA_ZIP"
elif grep -q "^yolo_data_dir:" "$RT"; then
    # ---------------- YOLO ----------------
    # dane YOLO przygotowuje tylko jedno zadanie (mkdir jest atomowy), pozostałe czekają na data.yaml
    if [ ! -f "$YOLO_DATA/data.yaml" ]; then
        if mkdir "$CC/yolo_data.lock" 2>/dev/null; then
            trap 'rmdir "$CC/yolo_data.lock" 2>/dev/null || true' EXIT
            python prepare_yolo.py --data-zip "$DATA_ZIP" --out "$YOLO_DATA"
            rmdir "$CC/yolo_data.lock"
        else
            echo "inne zadanie przygotowuje dane YOLO - czekam na $YOLO_DATA/data.yaml"
            while [ ! -f "$YOLO_DATA/data.yaml" ]; do
                [ -d "$CC/yolo_data.lock" ] || { echo "przygotowanie danych przerwane"; exit 1; }
                sleep 60
            done
        fi
    fi
    python -u train_yolo.py --config "$RT"            # sam wznawia od weights/last.pt
    python -u evaluate_yolo.py --weights "$RUN_DIR/weights/best.pt" --data-zip "$DATA_ZIP" \
        --map-data "$YOLO_DATA/data.yaml"
else
    # ---------------- CSRNet ----------------
    RESUME=""
    test -f "$RUN_DIR/last.pt" && RESUME="--resume $RUN_DIR/last.pt"
    python -u train.py --config "$RT" $RESUME
    python -u evaluate.py --checkpoint "$RUN_DIR/best.pt" --data-zip "$DATA_ZIP"
fi
# eksperyment „znane vs nowe pola”: dodatkowo test znanych pól (20% domen uczących, których model nie widział).
# To NIE jest oficjalny test - oficjalny test uruchamiamy ręcznie, raz, po zakończeniu treningów.
SPLIT_FILE=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1])).get('train_indices_file') or '')" "$RT")
if [ -n "$SPLIT_FILE" ]; then
    if grep -q "^yolo_data_dir:" "$RT"; then
        python -u evaluate_yolo.py --weights "$RUN_DIR/weights/best.pt" --data-zip "$DATA_ZIP" --split known_test \
            --indices-file "$SPLIT_FILE" --threshold-from "$RUN_DIR/eval_validation/conf_threshold.json"
    else
        python -u evaluate.py --checkpoint "$RUN_DIR/best.pt" --data-zip "$DATA_ZIP" --split known_test \
            --indices-file "$SPLIT_FILE"
    fi
fi
echo "=== $(date '+%F %T') | koniec | wyniki: $RUN_DIR"
