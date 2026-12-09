"""Latency percentiles and throughput from recorded requests.

Percentiles use linear interpolation on the sorted sample, including the
endpoints (the same idea as a linear percentile: rank = (n - 1) * p).
Throughput is completion tokens divided by the wall-clock makespan of the
batch, not the sum of per-request latencies.
"""

from __future__ import annotations

import math
from typing import Sequence


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    if pct < 0 or pct > 100:
        raise ValueError("pct must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def completion_throughput(completion_tokens: int, makespan_s: float) -> float | None:
    if makespan_s <= 0:
        return None
    return completion_tokens / makespan_s


def summarize_samples(
    samples: Sequence[dict],
    makespan_s: float,
    *,
    model_key: str,
    hf_id: str,
    task: str,
    batch_size: int,
    token_count_source: str,
    metrics_are_real: bool,
    gpu_run_confirmed: bool,
) -> dict:
    """Aggregate one (model, task, batch size) group.

    Failed requests stay in `n_errors` and in the makespan. They are left out
    of latency percentiles, token totals, and the quality rate so a downed
    server is not reported as bad Vietnamese.
    """
    successes = [sample for sample in samples if not sample.get("error")]
    latencies_ms = [float(sample["latency_ms"]) for sample in successes]
    prompt_tokens = sum(int(sample["prompt_tokens"]) for sample in successes)
    completion_tokens = sum(int(sample["completion_tokens"]) for sample in successes)
    n_requests = len(samples)
    n_errors = n_requests - len(successes)
    n_success = len(successes)

    def _rate(predicate) -> float | None:
        if n_success == 0:
            return None
        return sum(1 for sample in successes if predicate(sample)) / n_success

    quality_pass_rate = _rate(lambda sample: sample["quality"]["passed"])
    throughput = None
    if n_success:
        throughput = completion_throughput(completion_tokens, makespan_s)

    tokens_from_server = token_count_source == "server_usage"
    publishable = bool(
        gpu_run_confirmed
        and metrics_are_real
        and tokens_from_server
        and n_success > 0
        and n_errors == 0
    )
    return {
        "model_key": model_key,
        "hf_id": hf_id,
        "task": task,
        "batch_size": batch_size,
        "n_requests": n_requests,
        "n_success": n_success,
        "n_errors": n_errors,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "token_count_source": token_count_source,
        "makespan_s": makespan_s,
        "throughput_completion_tok_s": throughput,
        "latency_p50_ms": percentile(latencies_ms, 50) if latencies_ms else None,
        "latency_p95_ms": percentile(latencies_ms, 95) if latencies_ms else None,
        "latency_mean_ms": (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else None,
        "quality_pass_rate": quality_pass_rate,
        "diacritics_pass_rate": _rate(
            lambda sample: sample["quality"]["diacritics_pass"]
        ),
        "length_pass_rate": _rate(lambda sample: sample["quality"]["length_pass"]),
        "attribute_pass_rate": _rate(
            lambda sample: sample["quality"]["attribute_pass"]
        ),
        "banned_pass_rate": _rate(lambda sample: sample["quality"]["banned_pass"]),
        "metrics_are_real": metrics_are_real,
        "gpu_run_confirmed": gpu_run_confirmed,
        "publishable": publishable,
    }
