#!/usr/bin/env bash
set -euo pipefail
suite=/checkout/logs/grouped_rmsnorm_testing
work=$(mktemp -d)
git archive "$(head -1 /results/revisions.txt)" | tar -x -C "$work"
cd "$work"
if [[ -s /results/working-tree.patch ]]; then git apply /results/working-tree.patch; fi
export GIT_DIR=/checkout/.git GIT_WORK_TREE="$work" PYTHONPATH="$work"
single_rank=(torchrun --nnodes=1 --nproc-per-node=1 --master-addr=127.0.0.1 --master-port=29557)
python - <<'PY'
import platform
from importlib.metadata import version, PackageNotFoundError
import torch
print("Python", platform.python_version(), "Torch", torch.__version__, "CUDA", torch.version.cuda)
for name in ("deepspeed", "transformers", "mamba-ssm"):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "unavailable")
print("GPUs", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
case "$1" in
  hf-unit)
    exec python -m pytest -p no:cacheprovider -c tests/pytest.ini --junitxml=/results/pytest.xml -q \
      tests/unit/test_grouped_rmsnorm.py tests/unit/test_convert_neox_to_hf_pipeline.py ;;
  hf)
    exec "${single_rank[@]}" "$suite/native.py" hf ;;
  mamba-unit)
    exec python -m pytest -p no:cacheprovider -c tests/pytest.ini --junitxml=/results/pytest.xml -q \
      tests/unit/test_grouped_rmsnorm.py ;;
  unit)
    exec python -m pytest -p no:cacheprovider -c tests/pytest.ini --junitxml=/results/pytest.xml -q \
      tests/unit/test_{grouped_rmsnorm,qk_layernorm,v_norm,convert_neox_to_hf_pipeline}.py \
      "$suite/test_numerics.py" ;;
  mamba)
    overlay=$(mktemp -d)
    python -m zipfile -e /mamba.whl "$overlay"
    python -m zipfile -e /causal.whl "$overlay"
    sha256sum /mamba.whl /causal.whl > /results/wheels.sha256
    PYTHONPATH="$work:$work/tools/ckpts:$overlay" "${single_rank[@]}" "$suite/mamba.py" ;;
  native)
    "${single_rank[@]}" "$suite/native.py" native
    PYTHONOPTIMIZE=1 "${single_rank[@]}" "$suite/native.py" optimized
    base=$(mktemp -d)
    git archive "$(tail -1 /results/revisions.txt)" | tar -x -C "$base"
    PYTHONPATH="$base" "${single_rank[@]}" "$suite/native.py" upstream ;;
  training)
    export PYTHONPATH="$work:/checkout/logs/weight_decay_exclude_testing/moe_packages"
    data=/checkout/logs/inter_document_attention_1b_smoke/data
    mkdir -p data
    cp "$data"/gpt2-{vocab.json,merges.txt} data/
    for ext in idx bin; do cp "$data/wikitext2_raw/wikitext2_raw_text_document.$ext" "data/wiki.$ext"; done
    exec python "$suite/training.py" ;;
esac
