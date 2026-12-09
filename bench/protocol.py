"""Shared generation settings for a comparable run.

These are the planned measurement settings. They are not measured results.
"""

from __future__ import annotations

TEMPERATURE = 0.2
TOP_P = 0.9
SEED = 1
REAL_BATCH_SIZES = (1, 4, 8)
DRY_RUN_PRODUCT_LIMIT = 2
DEFAULT_MAX_MODEL_LEN = 4096
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
DEFAULT_DTYPE = "bfloat16"
DEFAULT_TENSOR_PARALLEL_SIZE = 1

# Tag checked on Docker Hub on 2026-12-09. That day `v0.35.0`, `latest`,
# and `latest-rocm101` shared one digest (sha256:6735b43d690ef…). Re-pull
# and record the digest on the VM; do not assume the tag is immutable.
DEFAULT_VLLM_ROCM_IMAGE = "vllm/vllm-openai-rocm:v0.35.0"

# AMD's ROCm docs, checked the same day, still publish this image while
# vLLM's own docs describe `rocm/vllm` as deprecated in favor of the
# upstream image above. Override VLLM_IMAGE to use it.
AMD_DOCUMENTED_VLLM_IMAGE = (
    "rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0"
)
