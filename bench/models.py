"""Open-weight instruct models planned for the Vietnamese shop-copy run.

Hugging Face repo ids below were checked with the public model API
(`https://huggingface.co/api/models/<id>`) on 2026-12-09. Re-check before a
GPU run in case a repo is renamed. Chat-template behavior on the ROCm vLLM
image was not executed in this repository (no GPU here).

Excluded on purpose, with the reason in comments:
- SeaLLMs/SeaLLM-7B-v2.5 exists, but its model card requires a strict BOS and
  a non-default chat string. SeaLLMs-v3-7B-Chat is the catalog entry instead.
- Qwen/Qwen2.5-0.5B-Instruct is listed only as a CPU/server smoke model. It is
  a different size class and must not be mixed into the 7B–9B comparison.
- google/gemma-3-4b-it exists and is gated. It is omitted so the Gemma slot
  stays the 9B instruct model, not a smaller generation.
"""

from __future__ import annotations

from dataclasses import dataclass


HF_CATALOG_CHECKED = "2026-12-09"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    license_note: str
    notes: str
    gated: bool = False
    enabled_by_default: bool = False
    cpu_smoke_only: bool = False
    # True when the id is real but the first GPU load still needs a manual
    # chat-template check before the model is compared.
    runtime_uncertain: bool = False
    server_extra_args: tuple[str, ...] = ()
    request_extra: dict | None = None

    @property
    def checked_on(self) -> str:
        return HF_CATALOG_CHECKED


# Qwen3 thinks by default. The benchmark asks for shop copy, so thinking is
# switched off at the server and again on each request. Flag name is from
# vLLM's serve docs (`--default-chat-template-kwargs`), not from a local run.
_QWEN3_THINKING_OFF = '{"enable_thinking": false}'


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="qwen2.5-7b-instruct",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        license_note="Hugging Face card lists Apache-2.0.",
        notes="Ungated 7B instruct baseline.",
        enabled_by_default=True,
    ),
    ModelSpec(
        key="qwen3-8b",
        hf_id="Qwen/Qwen3-8B",
        license_note="Hugging Face card lists Apache-2.0.",
        notes=(
            "Post-trained Qwen3 8.2B checkpoint. There is no separate "
            "Qwen3-8B-Instruct repo. Thinking mode is disabled for this "
            "benchmark so product copy is not mixed with chain-of-thought."
        ),
        enabled_by_default=True,
        server_extra_args=(
            "--default-chat-template-kwargs",
            _QWEN3_THINKING_OFF,
        ),
        request_extra={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    ModelSpec(
        key="llama-3.1-8b-instruct",
        hf_id="meta-llama/Llama-3.1-8B-Instruct",
        license_note="Hugging Face card lists the Llama 3.1 Community License. Gated.",
        notes=(
            "Llama 3.x 8B instruct checkpoint. Accept the gate on the Hugging "
            "Face account that will download weights, then set HF_TOKEN. "
            "Left out of the default set so the first VM run is not blocked "
            "on a license click."
        ),
        gated=True,
    ),
    ModelSpec(
        key="gemma-2-9b-it",
        hf_id="google/gemma-2-9b-it",
        license_note="Hugging Face card lists the Gemma license. Gated.",
        notes=(
            "Gemma-class instruct model in the 9B range. Same gate/token "
            "requirement as Llama. Not in the default set."
        ),
        gated=True,
    ),
    ModelSpec(
        key="seallms-v3-7b-chat",
        hf_id="SeaLLMs/SeaLLMs-v3-7B-Chat",
        license_note=(
            "Hugging Face API license field is 'other'. Read the model card "
            "before use."
        ),
        notes=(
            "Southeast Asian chat model with Vietnamese in its training mix. "
            "Publicly listed (not gated) on the check date. This is the "
            "SeaLLM-family entry used instead of SeaLLM-7B-v2.5."
        ),
        enabled_by_default=True,
    ),
    ModelSpec(
        key="vistral-7b-chat",
        hf_id="Viet-Mistral/Vistral-7B-Chat",
        license_note="Hugging Face card lists AFL-3.0. Gated.",
        notes=(
            "Vietnamese-tuned Mistral chat model. The model card says a "
            "specific chat template is required for correct answers. Treat "
            "the first load as a smoke test and keep it out of the comparison "
            "table until the template is confirmed on vLLM."
        ),
        gated=True,
        runtime_uncertain=True,
    ),
    ModelSpec(
        key="qwen2.5-0.5b-instruct",
        hf_id="Qwen/Qwen2.5-0.5B-Instruct",
        license_note="Hugging Face card lists Apache-2.0.",
        notes=(
            "Tiny instruct model for an optional CPU or first-container smoke "
            "test. Do not report it next to the 7B–9B models as the same class."
        ),
        cpu_smoke_only=True,
    ),
)

_BY_KEY = {model.key: model for model in MODELS}
if len(_BY_KEY) != len(MODELS):
    raise RuntimeError("duplicate model keys in catalog")


def get_model(key: str) -> ModelSpec:
    try:
        return _BY_KEY[key]
    except KeyError as exc:
        known = ", ".join(model.key for model in MODELS)
        raise KeyError(f"unknown model {key!r}. Known keys: {known}") from exc


def default_models() -> list[ModelSpec]:
    return [
        model
        for model in MODELS
        if model.enabled_by_default and not model.cpu_smoke_only
    ]


def vllm_serve_args(key: str, max_model_len: int = 4096) -> list[str]:
    """Arguments passed to the vLLM OpenAI server inside the ROCm image.

    The image entrypoint already starts the server; these are server flags
    only (`--model`, not a second `vllm serve`).
    """
    from bench.protocol import (
        DEFAULT_DTYPE,
        DEFAULT_GPU_MEMORY_UTILIZATION,
        DEFAULT_TENSOR_PARALLEL_SIZE,
    )

    model = get_model(key)
    args = [
        "--model",
        model.hf_id,
        "--served-model-name",
        model.hf_id,
        "--dtype",
        DEFAULT_DTYPE,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(DEFAULT_GPU_MEMORY_UTILIZATION),
        "--tensor-parallel-size",
        str(DEFAULT_TENSOR_PARALLEL_SIZE),
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    args.extend(model.server_extra_args)
    return args
