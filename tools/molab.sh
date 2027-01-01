#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export LC_ALL=C LANG=C PYTHONUTF8=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export SC_HOME="${SC_HOME:-/marimo/smallcap}"
# Safe-path Python may omit the script directory. Include it for all subprocesses.
export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
if [[ $1 == check-imports ]]; then
    exec python3 -P -c 'import storage, train_base; print("Local imports OK:", storage.__file__)'
fi
if [[ $1 == all || $1 == tail ]]; then
    exec python3 tools/launch.py "$@"
fi
[[ $1 == worker && $2 == coco ]] || exit 2
export PATH="$SC_HOME/bin:$PATH"
export PIP_CACHE_DIR="$SC_HOME/pip-cache"
export RCLONE_CONFIG=/marimo/secrets/rclone.conf
echo "SmallCap Base 7M on $(git rev-parse HEAD) run $3"
trap 'echo "Worker failed at line $LINENO, check log above" >&2' ERR
python3 tools/bootstrap.py
python3 -c 'import torch,torchvision; assert torch.cuda.is_available(), "Select GPU"; print(torch.__version__,torch.cuda.get_device_name())'
v=.venv-molab
if [[ ! -x $v/bin/python ]]; then
    python3 -m venv --system-site-packages "$v" || uv venv --system-site-packages --seed --python "$(command -v python3)" "$v"
fi
py="$v/bin/python"
"$py" -m pip --version >/dev/null || uv pip install --python "$py" pip
"$py" -m pip install --disable-pip-version-check -q -r tools/requirements-molab.txt
if [[ $3 == probe-7m-01 ]]; then
    echo "Validation diagnostics only. Frozen Yova/SmallCap7M, no training."
    exec "$py" tools/probe.py "$3"
fi
if [[ $3 == contrast-7m-01 ]]; then
    echo "One-stage contrast training with frozen SmallCap 7M"
    exec "$py" tools/contrast_train.py "$3"
fi
if [[ $3 == joint-7m-01 ]]; then
    echo "Joint training from fresh bridge + contrast weights"
    exec "$py" tools/joint.py "$3"
fi
if [[ $3 == leftjoin-7m-01 ]]; then
    echo "Visual Left Join: one-stage joint SmallCap bridges, Contrast, visual proposal and transfer"
    exec "$py" tools/join_train.py "$3"
fi
if [[ $3 == ema-7m-01 ]]; then
    echo "One-stage SmallCap 7M student with leave-one-out EMA teacher"
    exec "$py" tools/ema_train.py "$3"
fi
if [[ $3 == crossed-7m-01 ]]; then
    echo "One-stage SmallCap 7M bridge fine-tuning with crossed retrieval prompts"
    exec "$py" tools/crossed_train.py "$3"
fi
if [[ $3 == decompose-7m-01 ]]; then
    echo "One stage, frozen SmallCap 7M + visual token decomposition"
    exec "$py" tools/decompose_train.py "$3"
fi
if [[ $3 == decompose-ft-7m-01 ]]; then
    echo "One-stage fine-tuning of the released SmallCap 7M bridge and new visual token decomposer"
    exec "$py" tools/decompose_train.py "$3"
fi
if [[ $3 == decompose-ft-7m-02 ]]; then
    echo "Extend decompose-ft-7m-01 from epoch 6 through 9, new low-LR cosine"
    exec "$py" tools/decompose_train.py "$3"
fi
[[ $3 == base-7m-* ]] || exit 2
"$py" -m pip install --disable-pip-version-check -q --no-deps --no-build-isolation "clip @ git+https://github.com/openai/CLIP.git@a9b1bf5920416aaeaec965c25dd9e8f98c864f16"
"$py" -c 'import storage, train_base, captions, model, patches, clip, torch, transformers, jdk4py, jpype; print("CUDA",torch.version.cuda,"Transformers",transformers.__version__)'
exec "$py" tools/train_base.py "$3"
