#!/usr/bin/env bash
# Run vi-shop-llm-bench on a laptop (mock) or an AMD ROCm GPU VM.
#
#   bash scripts/run_amd_cloud.sh --dry-run
#   bash scripts/run_amd_cloud.sh --cpu --base-url http://127.0.0.1:8000/v1
#   bash scripts/run_amd_cloud.sh --gpu
#
# --dry-run uses the mock backend. It does not download weights and it does
# not measure a GPU. CI uses this mode.
#
# --gpu expects an AMD host with /dev/kfd (MI300X on AMD Developer Cloud).
# It pulls the official vLLM ROCm image, serves one catalog model at a time,
# and writes a separate output directory per model.
#
# Default image, checked on Docker Hub on 2026-12-09:
#   vllm/vllm-openai-rocm:v0.35.0
# That day this tag shared its digest with `latest` and `latest-rocm101`.
# Docs: https://docs.vllm.ai/en/latest/deployment/docker/
# vLLM's docs describe AMD's `rocm/vllm` images as deprecated.
# AMD's ROCm docs, checked the same day, still publish a MI300X-capable tag:
#   rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0
#   https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html
# Re-check both pages on the day of the run and pin the digest you actually pull.
#   export VLLM_IMAGE=vllm/vllm-openai-rocm:v0.35.0

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

if command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  PY=python
fi

MODE=""
OUTPUT_DIR=""
MODELS=""
LIMIT=""
BATCH_SIZES=""
BASE_URL=""
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai-rocm:v0.35.0}"
PORT="${VLLM_PORT:-8000}"
CONTAINER="${VLLM_CONTAINER:-vi-shop-vllm-bench}"
CONTAINER_STARTED=0

usage() {
  cat << 'EOF'
Usage:
  scripts/run_amd_cloud.sh --dry-run [--output-dir DIR] [--models KEYS] [--limit N] [--batch-sizes LIST]
  scripts/run_amd_cloud.sh --cpu --base-url URL [--models KEYS] [--limit N] [--batch-sizes LIST] [--output-dir DIR]
  scripts/run_amd_cloud.sh --gpu [--models KEYS] [--limit N] [--batch-sizes LIST] [--output-dir DIR]

--dry-run   Mock backend for CI and laptops. No GPU, no weights.
--cpu       Benchmark client against a vLLM server you already started.
            Optional tiny model (start it yourself, this script does not download it):
              vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000
--gpu       AMD ROCm VM. Serves each model with the official vLLM ROCm image.

Environment:
  HF_TOKEN or HUGGING_FACE_HUB_TOKEN   required only for gated models
  VLLM_IMAGE                           default vllm/vllm-openai-rocm:v0.35.0
  VLLM_PORT                            host port (default 8000)
  HF_HOME                              weight cache mounted into the container
EOF
}

cleanup() {
  if [[ "$CONTAINER_STARTED" == 1 ]] && command -v docker >/dev/null 2>&1; then
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) MODE=dry-run; shift ;;
    --gpu) MODE=gpu; shift ;;
    --cpu) MODE=cpu; shift ;;
    --output-dir)
      OUTPUT_DIR="${2:-}"
      shift 2
      ;;
    --models)
      MODELS="${2:-}"
      shift 2
      ;;
    --limit)
      LIMIT="${2:-}"
      shift 2
      ;;
    --batch-sizes)
      BATCH_SIZES="${2:-}"
      shift 2
      ;;
    --base-url)
      BASE_URL="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  usage >&2
  exit 2
fi

"$PY" - << 'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10+ is required")
PY

"$PY" -m bench validate-data data/products_vi.jsonl

limit_args=()
if [[ -n "$LIMIT" ]]; then
  limit_args=(--limit "$LIMIT")
fi
batch_args=()
if [[ -n "$BATCH_SIZES" ]]; then
  batch_args=(--batch-sizes "$BATCH_SIZES")
fi
model_args=()
if [[ -n "$MODELS" ]]; then
  model_args=(--models "$MODELS")
fi

if [[ "$MODE" == dry-run ]]; then
  OUT="${OUTPUT_DIR:-results/dry-run}"
  mkdir -p "$OUT"
  "$PY" -m bench run \
    --dry-run \
    --output-dir "$OUT" \
    --overwrite \
    ${model_args[@]+"${model_args[@]}"} \
    ${limit_args[@]+"${limit_args[@]}"} \
    ${batch_args[@]+"${batch_args[@]}"}
  exit 0
fi

if [[ "$MODE" == cpu ]]; then
  if [[ -z "$BASE_URL" ]]; then
    echo "CPU mode needs --base-url pointing at a vLLM server you already started." >&2
    echo "Example (this script does not run it):" >&2
    echo "  vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000" >&2
    exit 2
  fi
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  OUT="${OUTPUT_DIR:-results/cpu-smoke/${stamp}}"
  mkdir -p "$OUT"
  if [[ -z "$MODELS" ]]; then
    model_args=(--models qwen2.5-0.5b-instruct)
  fi
  if [[ -z "$LIMIT" ]]; then
    limit_args=(--limit 2)
  fi
  if [[ -z "$BATCH_SIZES" ]]; then
    batch_args=(--batch-sizes 1)
  fi
  "$PY" -m bench run \
    --backend openai \
    --base-url "$BASE_URL" \
    --output-dir "$OUT" \
    --hardware-note "CPU or external server; gpu_run_confirmed was not set" \
    ${model_args[@]+"${model_args[@]}"} \
    ${limit_args[@]+"${limit_args[@]}"} \
    ${batch_args[@]+"${batch_args[@]}"}
  exit $?
fi

# --gpu
if [[ ! -e /dev/kfd ]]; then
  echo "GPU mode needs /dev/kfd (AMD ROCm). This host does not have it." >&2
  echo "Use --dry-run on a machine without an AMD GPU." >&2
  exit 1
fi
if [[ ! -e /dev/dri ]]; then
  echo "GPU mode needs /dev/dri. This host does not have it." >&2
  exit 1
fi
if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not on PATH." >&2
  exit 1
fi

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_ROOT="${OUTPUT_DIR:-results/runs}/${stamp}"
mkdir -p "$RUN_ROOT"
if command -v rocminfo >/dev/null 2>&1; then
  rocminfo > "$RUN_ROOT/host_rocminfo.txt" || echo "rocminfo failed" > "$RUN_ROOT/host_rocminfo.txt"
else
  echo "rocminfo is not installed; GPU name was not probed." > "$RUN_ROOT/host_rocminfo.txt"
fi

echo "pulling ${VLLM_IMAGE}"
docker pull "$VLLM_IMAGE"
image_id="$(docker image inspect "$VLLM_IMAGE" --format '{{.Id}}')"
image_digests="$(docker image inspect "$VLLM_IMAGE" --format '{{json .RepoDigests}}')"
IMAGE_REF="${VLLM_IMAGE} id=${image_id} digests=${image_digests}"
printf '%s\n' "$IMAGE_REF" > "$RUN_ROOT/image_ref.txt"
HW_NOTE="operator invoked --gpu; /dev/kfd is present. Read host_rocminfo.txt before publishing. Do not assume the GPU name."

if [[ -z "$MODELS" ]]; then
  MODELS="$("$PY" -m bench list-models --default --keys-only | "$PY" -c 'import sys; print(",".join(line.strip() for line in sys.stdin if line.strip()))')"
fi
if [[ -z "$BATCH_SIZES" ]]; then
  BATCH_SIZES="1,4,8"
fi
IFS=',' read -r -a MODEL_KEYS <<< "$MODELS"

HF_CACHE="${HF_HOME:-${HOME}/.cache/huggingface}"
mkdir -p "$HF_CACHE"
token_args=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  token_args=(-e "HF_TOKEN=${HF_TOKEN}" -e "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}")
elif [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  token_args=(-e "HUGGING_FACE_HUB_TOKEN=${HUGGING_FACE_HUB_TOKEN}" -e "HF_TOKEN=${HUGGING_FACE_HUB_TOKEN}")
fi

CONTAINER_STARTED=1
for key in "${MODEL_KEYS[@]}"; do
  key="$(echo "$key" | tr -d '[:space:]')"
  if [[ -z "$key" ]]; then
    continue
  fi
  echo "starting vLLM for ${key}"
  args_file="$RUN_ROOT/${key}.vllm-args"
  "$PY" -m bench vllm-args "$key" > "$args_file"
  mapfile -t SERVE_ARGS < "$args_file"
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker run -d --name "$CONTAINER" --rm \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add video \
    --cap-add SYS_PTRACE \
    --security-opt seccomp=unconfined \
    --ipc host \
    -p "${PORT}:8000" \
    -v "${HF_CACHE}:/root/.cache/huggingface" \
    ${token_args[@]+"${token_args[@]}"} \
    "$VLLM_IMAGE" \
    "${SERVE_ARGS[@]}"

  if ! "$PY" - "http://127.0.0.1:${PORT}/health" << 'PY'
import sys
import time
import urllib.request

url = sys.argv[1]
print(f"waiting for {url}", flush=True)
for attempt in range(1, 181):
    try:
        urllib.request.urlopen(url, timeout=3)
    except Exception:
        if attempt % 6 == 0:
            print(f"still waiting ({attempt}/180)", flush=True)
        time.sleep(10)
        continue
    print("server is up", flush=True)
    raise SystemExit(0)
print("server did not become healthy", flush=True)
raise SystemExit(1)
PY
  then
    echo "vLLM did not become healthy for ${key}. Last logs:" >&2
    docker logs --tail 80 "$CONTAINER" >&2 || true
    exit 1
  fi

  model_out="$RUN_ROOT/$key"
  "$PY" -m bench run \
    --backend openai \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --models "$key" \
    --batch-sizes "$BATCH_SIZES" \
    --output-dir "$model_out" \
    --hardware-note "$HW_NOTE" \
    --image-ref "$IMAGE_REF" \
    --gpu-run-confirmed \
    ${limit_args[@]+"${limit_args[@]}"}
  docker stop "$CONTAINER" >/dev/null
done

echo "GPU run folders are under ${RUN_ROOT}"
echo "Publish a metrics row only when publishable is true and host_rocminfo.txt matches the machine you mean to report."
