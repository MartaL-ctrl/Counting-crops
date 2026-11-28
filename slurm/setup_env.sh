#!/bin/bash -l
# Odtworzenie środowiska Pythona na Athenie w $SCRATCH/counting-crops/venv.
# Uruchamiać w sesji interaktywnej na węźle GPU (docs/plgrid.md, krok 4), z katalogu $CC/code:
#   bash slurm/setup_env.sh
#
# Komendy instalacji PyTorcha nie ma tu na stałe: wpisz ją do pliku slurm/torch_pip.txt
# (argumenty pip z https://pytorch.org/get-started/previous-versions/, v2.14.1, CUDA 13.0, bez "pip install"),
# np. jedna linia w stylu: torch==2.14.1 torchvision==<wersja> --index-url <adres z tej strony>
# $SCRATCH jest czyszczony (pliki starsze niż 30 dni), więc ten skrypt pozwala odtworzyć środowisko w kilka minut.

set -eo pipefail
CC="$SCRATCH/counting-crops"
export PIP_CACHE_DIR="$SCRATCH/pip-cache"      # pamięć podręczna pip poza małym $HOME
export TORCH_HOME="$SCRATCH/torch-cache" YOLO_CONFIG_DIR="$SCRATCH/ultralytics-config"   # jw. dla wag wstępnych

test -f slurm/torch_pip.txt || { echo "brak slurm/torch_pip.txt (patrz opis na górze skryptu)"; exit 1; }

module load GCCcore/14.3.0 Python/3.13.5
python3 -m venv "$CC/venv"
source "$CC/venv/bin/activate"
python -m pip install --upgrade pip

# kolejność ma znaczenie: najpierw PyTorch, żeby ultralytics nie dociągnął innej wersji
pip install $(cat slurm/torch_pip.txt)
pip install -r requirements.txt
pip install ultralytics==8.4.215

python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# wagi wstępne pobrane raz, z góry (VGG16 dla CSRNet do $TORCH_HOME, yolo26m.pt do katalogu z kodem)
python -c "from torchvision.models import vgg16, VGG16_Weights; vgg16(weights=VGG16_Weights.IMAGENET1K_V1); print('VGG16 OK')"
python -c "from ultralytics import YOLO; YOLO('yolo26m.pt'); print('yolo26m.pt OK')"
pip freeze > env_plgrid.txt
{ echo "python $(python --version 2>&1)"; module list 2>&1 | tr -s ' '; } > env_plgrid_modules.txt
echo "gotowe: $CC/venv | wersje: env_plgrid.txt, env_plgrid_modules.txt"
