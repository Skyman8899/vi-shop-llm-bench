"""Run the product-copy benchmark and export samples plus metrics."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from bench import __version__
from bench.backends import Job, MockBackend, OpenAICompatBackend
from bench.data import load_products
from bench.export import write_run
from bench.metrics import summarize_samples
from bench.models import ModelSpec, default_models, get_model
from bench.prompts import TASK_ORDER, build_messages, get_task
from bench.protocol import DRY_RUN_PRODUCT_LIMIT, REAL_BATCH_SIZES
from bench.quality import check_quality


@dataclass
class RunConfig:
    products_path: Path
    output_dir: Path
    backend_name: str
    base_url: str
    api_key: str
    model_keys: list[str]
    task_keys: list[str]
    batch_sizes: list[int]
    limit: int | None
    temperature: float
    top_p: float
    seed: int
    timeout_s: float
    overwrite: bool
    hardware_note: str | None
    image_ref: str | None
    dry_run: bool
    gpu_run_confirmed: bool


@dataclass
class RunOutput:
    output_dir: Path
    meta: dict
    metrics: list[dict]
    samples: list[dict]
    exit_code: int


def resolve_config(config: RunConfig) -> RunConfig:
    """Apply dry-run defaults. Dry-run always uses the mock backend."""
    model_keys = list(config.model_keys)
    task_keys = list(config.task_keys) or list(TASK_ORDER)
    batch_sizes = list(config.batch_sizes)
    limit = config.limit
    backend_name = config.backend_name
    gpu_run_confirmed = config.gpu_run_confirmed
    if config.dry_run:
        backend_name = "mock"
        gpu_run_confirmed = False
        if not model_keys:
            model_keys = [default_models()[0].key]
        if not batch_sizes:
            batch_sizes = [1]
        if limit is None:
            limit = DRY_RUN_PRODUCT_LIMIT
    else:
        if not model_keys:
            model_keys = [model.key for model in default_models()]
        if not batch_sizes:
            batch_sizes = list(REAL_BATCH_SIZES)
    if backend_name == "mock":
        gpu_run_confirmed = False
    return RunConfig(
        products_path=config.products_path,
        output_dir=config.output_dir,
        backend_name=backend_name,
        base_url=config.base_url,
        api_key=config.api_key,
        model_keys=model_keys,
        task_keys=task_keys,
        batch_sizes=batch_sizes,
        limit=limit,
        temperature=config.temperature,
        top_p=config.top_p,
        seed=config.seed,
        timeout_s=config.timeout_s,
        overwrite=config.overwrite,
        hardware_note=config.hardware_note,
        image_ref=config.image_ref,
        dry_run=config.dry_run or backend_name == "mock",
        gpu_run_confirmed=gpu_run_confirmed,
    )


def run_benchmark(config: RunConfig) -> RunOutput:
    config = resolve_config(config)
    output_dir = config.output_dir
    if (output_dir / "metrics.json").exists() and not config.overwrite:
        raise FileExistsError(
            f"{output_dir} already has metrics.json. Pass --overwrite to replace it."
        )
    for batch_size in config.batch_sizes:
        if batch_size < 1:
            raise ValueError("batch size must be >= 1")
    if config.limit is not None and config.limit < 1:
        raise ValueError("limit must be >= 1")

    products = load_products(config.products_path)
    if config.limit is not None:
        products = products[: config.limit]
    models = [get_model(key) for key in config.model_keys]
    tasks = [get_task(key) for key in config.task_keys]
    backend = _make_backend(config)

    samples: list[dict] = []
    metrics: list[dict] = []
    for model in models:
        for batch_size in config.batch_sizes:
            for task in tasks:
                jobs = [
                    Job(
                        model=model,
                        task=task,
                        product=product,
                        messages=build_messages(task, product),
                        temperature=config.temperature,
                        top_p=config.top_p,
                        seed=config.seed,
                        timeout_s=config.timeout_s,
                    )
                    for product in products
                ]
                generations, makespan_s = backend.generate_many(jobs, batch_size)
                group: list[dict] = []
                for job, generation in zip(jobs, generations):
                    quality = check_quality(task, job.product, generation.text)
                    sample = {
                        "product_id": job.product["id"],
                        "product": {
                            "name": job.product["name"],
                            "category": job.product["category"],
                            "attributes": job.product["attributes"],
                            "price_vnd": job.product["price_vnd"],
                            "target_platform": job.product["target_platform"],
                            "synthetic": job.product["synthetic"],
                        },
                        "model_key": model.key,
                        "hf_id": model.hf_id,
                        "task": task.key,
                        "batch_size": batch_size,
                        "backend": backend.name,
                        "metrics_are_real": False
                        if generation.token_count_source != "server_usage"
                        else backend.metrics_are_real,
                        "text": generation.text,
                        "user_prompt": job.messages[1]["content"],
                        "prompt_tokens": generation.prompt_tokens,
                        "completion_tokens": generation.completion_tokens,
                        "token_count_source": generation.token_count_source,
                        "latency_ms": generation.latency_ms,
                        "finish_reason": generation.finish_reason,
                        "error": generation.error,
                        "quality": quality.to_dict(),
                    }
                    group.append(sample)
                    samples.append(sample)
                token_sources = {sample["token_count_source"] for sample in group if not sample["error"]}
                if token_sources == {"server_usage"}:
                    token_source = "server_usage"
                elif not token_sources:
                    token_source = "none"
                elif len(token_sources) == 1:
                    token_source = next(iter(token_sources))
                else:
                    token_source = "mixed"
                group_real = bool(
                    backend.metrics_are_real and token_source == "server_usage" and any(
                        not sample["error"] for sample in group
                    )
                )
                metrics.append(
                    summarize_samples(
                        group,
                        makespan_s,
                        model_key=model.key,
                        hf_id=model.hf_id,
                        task=task.key,
                        batch_size=batch_size,
                        token_count_source=token_source,
                        metrics_are_real=group_real,
                        gpu_run_confirmed=config.gpu_run_confirmed,
                    )
                )

    any_real = any(row["metrics_are_real"] for row in metrics)
    meta = _meta(config, models, products, any_real)
    write_run(output_dir, meta, metrics, samples)
    exit_code = 0
    if config.backend_name == "openai" and any(row["n_errors"] for row in metrics):
        exit_code = 1
    if config.backend_name == "openai" and metrics and all(row["n_success"] == 0 for row in metrics):
        exit_code = 1
    return RunOutput(output_dir, meta, metrics, samples, exit_code)


def _make_backend(config: RunConfig):
    if config.backend_name == "mock":
        return MockBackend()
    if config.backend_name == "openai":
        return OpenAICompatBackend(config.base_url, config.api_key)
    raise ValueError(f"unknown backend {config.backend_name!r}")


def _meta(config: RunConfig, models: list[ModelSpec], products: list[dict], metrics_are_real: bool) -> dict:
    if config.backend_name == "mock":
        disclaimer = (
            "Mock/dry-run output. Latencies are local placeholder overhead and "
            "token counts are a character estimate. Do not report these numbers "
            "as GPU results or put them in the README results table."
        )
    elif metrics_are_real and config.gpu_run_confirmed:
        disclaimer = (
            "Requests were served by an OpenAI-compatible server and this process "
            "was started with GPU confirmation. Confirm the saved rocminfo output "
            "before publishing. This file is the measurement; do not retype numbers."
        )
    else:
        disclaimer = (
            "Live server output. gpu_run_confirmed is false, or token counts did "
            "not come from server usage. Do not label this row as an MI300X result "
            "until both are true and the hardware note matches the machine."
        )
    return {
        "benchmark": "vi-shop-llm-bench",
        "version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "backend": config.backend_name,
        "metrics_are_real": metrics_are_real,
        "gpu_run_confirmed": config.gpu_run_confirmed,
        "hardware_note": config.hardware_note,
        "image_ref": config.image_ref,
        "disclaimer": disclaimer,
        "dry_run": config.backend_name == "mock",
        "products_path": str(config.products_path),
        "n_products": len(products),
        "product_ids": [product["id"] for product in products],
        "models": [
            {
                "key": model.key,
                "hf_id": model.hf_id,
                "gated": model.gated,
                "license_note": model.license_note,
                "runtime_uncertain": model.runtime_uncertain,
                "cpu_smoke_only": model.cpu_smoke_only,
                "catalog_checked_on": model.checked_on,
            }
            for model in models
        ],
        "tasks": list(config.task_keys),
        "batch_sizes": list(config.batch_sizes),
        "protocol": {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "seed": config.seed,
            "client_concurrency_is_batch_size": True,
            "note": (
                "Batch size is the number of in-flight HTTP requests. vLLM "
                "batches them on the server. Seed is sent on the request; GPU "
                "kernels can still be nondeterministic."
            ),
        },
    }


def _git_commit() -> str | None:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.strip() or None

