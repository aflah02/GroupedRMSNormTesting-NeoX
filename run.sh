#!/usr/bin/env bash
set -euo pipefail
mode=${1:?choose unit, native, training, mamba, mamba-unit, hf, or hf-unit}
suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
image=${NEOX_IMAGE:-eleutherai/gpt-neox:main-te}
mounts=()
case "$mode" in
  unit|mamba-unit|hf-unit) devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=) ;;
  native|hf) devices=(--gpus "device=${GPU_ONE:-0}") ;;
  mamba)
    devices=(--gpus "device=${GPU_ONE:-0}")
    mamba_wheel=${MAMBA_WHEEL:-/tmp/grouped-rmsnorm-mamba-1.2.2.whl}
    causal_wheel=${CAUSAL_WHEEL:-/tmp/grouped-rmsnorm-causal-conv1d-1.2.2.whl}
    for wheel in "$mamba_wheel" "$causal_wheel"; do test -f "$wheel"; done
    mounts=(--volume "$mamba_wheel:/mamba.whl:ro" --volume "$causal_wheel:/causal.whl:ro") ;;
  training) devices=(--gpus "\"device=${GPU_PAIR:-0,1}\"") ;;
  *) exit 2 ;;
esac
mkdir -p "$suite/runs"
run=$(mktemp -d "$suite/runs/$mode-XXXXXXXX")
git -C "$repo" rev-parse HEAD upstream/main > "$run/revisions.txt"
git -C "$repo" diff --binary HEAD > "$run/working-tree.patch"
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$image" > "$run/image.txt"
owner="$(id -u):$(id -g)"
if [[ $(docker info --format '{{json .SecurityOptions}}') == *'"name=rootless"'* ]]; then
  owner=0:0
fi
echo "Results: $run"
set +e
docker run --rm --pull=never --network none --shm-size=2g --user "$owner" "${devices[@]}" "${mounts[@]}" \
  --volume "$repo:/checkout:ro" --volume "$run:/results" --workdir /checkout \
  --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 \
  --env WANDB_MODE=disabled --env HF_HUB_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false \
  --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env 'GIT_CONFIG_VALUE_0=*' \
  --entrypoint bash "$image" /checkout/logs/grouped_rmsnorm_testing/inside.sh "$mode" \
  2>&1 | tee "$run/console.log"
codes=("${PIPESTATUS[@]}")
set -e
echo "${codes[0]}" > "$run/exit_code"
if (( codes[0] )); then exit "${codes[0]}"; fi
exit "${codes[1]}"
