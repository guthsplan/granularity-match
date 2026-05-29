#!/bin/bash

set -e

ENV_FILE="${1:-environment.farmatch.yml}"
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ENV_NAME="$(python - <<PY
import pathlib, re
text = pathlib.Path("$SCRIPT_DIR/$ENV_FILE").read_text()
match = re.search(r"^name:\\s*(\\S+)\\s*$", text, re.M)
print(match.group(1) if match else "farmatch")
PY
)"

echo "=========================================="
echo "granularity-match server setup"
echo "=========================================="
echo "Environment file: $ENV_FILE"
echo "Environment name: $ENV_NAME"
echo ""

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Conda environment already exists: $ENV_NAME"
else
    conda env create -f "$SCRIPT_DIR/$ENV_FILE" -y
fi

eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

bash "$SCRIPT_DIR/download_checkpoints.sh"

python - <<'PY'
imports = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("roma", "roma"),
    ("gradio", "gradio"),
    ("cv2", "opencv-python"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("einops", "einops"),
    ("trimesh", "trimesh"),
    ("yacs", "yacs"),
    ("ultralytics", "ultralytics"),
    ("pycocotools", "pycocotools"),
    ("PIL", "pillow"),
    ("pillow_heif", "pillow-heif"),
    ("rerun", "rerun-sdk"),
]
for module, package in imports:
    __import__(module)
    print(f"OK {package}")
PY

echo ""
echo "Setup complete."
echo "Next:"
echo "  conda activate $ENV_NAME"
echo "  python eval_ours.py --config configs/ours.yaml"
