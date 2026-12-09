from __future__ import annotations

from bench.models import MODELS, default_models, get_model, vllm_serve_args


def test_catalog_ids_match_the_hf_check():
    ids = {model.key: model.hf_id for model in MODELS}
    assert ids == {
        "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
        "qwen3-8b": "Qwen/Qwen3-8B",
        "llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
        "gemma-2-9b-it": "google/gemma-2-9b-it",
        "seallms-v3-7b-chat": "SeaLLMs/SeaLLMs-v3-7B-Chat",
        "vistral-7b-chat": "Viet-Mistral/Vistral-7B-Chat",
        "qwen2.5-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    }


def test_default_set_is_ungated_and_not_the_tiny_model():
    keys = [model.key for model in default_models()]
    assert keys == [
        "qwen2.5-7b-instruct",
        "qwen3-8b",
        "seallms-v3-7b-chat",
    ]
    for model in default_models():
        assert not model.gated
        assert not model.cpu_smoke_only
        assert not model.runtime_uncertain
    vistral = get_model("vistral-7b-chat")
    assert vistral.runtime_uncertain
    assert vistral.gated
    assert get_model("qwen2.5-0.5b-instruct").cpu_smoke_only


def test_qwen3_serve_args_disable_thinking_and_llama_does_not():
    qwen_args = vllm_serve_args("qwen3-8b", max_model_len=4096)
    assert qwen_args[qwen_args.index("--model") + 1] == "Qwen/Qwen3-8B"
    extra = qwen_args[qwen_args.index("--default-chat-template-kwargs") + 1]
    assert "enable_thinking" in extra
    assert "false" in extra
    llama_args = vllm_serve_args("llama-3.1-8b-instruct")
    assert "--default-chat-template-kwargs" not in llama_args
    assert "--dtype" in llama_args
    assert llama_args[llama_args.index("--max-model-len") + 1] == "4096"
