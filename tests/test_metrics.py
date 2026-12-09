from __future__ import annotations

import pytest

from bench.metrics import completion_throughput, percentile, summarize_samples


def test_percentile_interpolates_known_series():
    values = [10, 20, 30, 40, 100]
    assert percentile(values, 50) == 30
    assert percentile(values, 95) == pytest.approx(88)
    assert percentile([7], 95) == 7
    with pytest.raises(ValueError):
        percentile([], 50)


def test_throughput_uses_makespan():
    assert completion_throughput(100, 2) == 50
    assert completion_throughput(100, 0) is None


def _sample(passed: bool, latency_ms: float, completion_tokens: int, error: str | None = None) -> dict:
    return {
        "error": error,
        "latency_ms": latency_ms,
        "prompt_tokens": 10,
        "completion_tokens": 0 if error else completion_tokens,
        "quality": {
            "passed": passed,
            "diacritics_pass": passed,
            "length_pass": passed,
            "attribute_pass": passed,
            "banned_pass": True,
        },
    }


def test_summary_excludes_errors_from_latency_and_tokens():
    samples = [
        _sample(True, 100, 40),
        _sample(True, 300, 60),
        _sample(False, 9999, 0, error="HTTP 500"),
    ]
    row = summarize_samples(
        samples,
        makespan_s=2.0,
        model_key="qwen2.5-7b-instruct",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        task="shopee",
        batch_size=4,
        token_count_source="server_usage",
        metrics_are_real=True,
        gpu_run_confirmed=True,
    )
    assert row["n_requests"] == 3
    assert row["n_success"] == 2
    assert row["n_errors"] == 1
    assert row["completion_tokens"] == 100
    assert row["throughput_completion_tok_s"] == 50
    assert row["latency_p50_ms"] == 200
    assert row["quality_pass_rate"] == 1
    # An errored request keeps the row out of the README table.
    assert row["publishable"] is False


def test_publishable_requires_confirmed_gpu_and_server_tokens():
    samples = [_sample(True, 100, 40)]
    common = dict(
        samples=samples,
        makespan_s=1.0,
        model_key="qwen2.5-7b-instruct",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        task="social",
        batch_size=1,
    )
    mock_row = summarize_samples(
        **common,
        token_count_source="char_div_4_estimate",
        metrics_are_real=False,
        gpu_run_confirmed=False,
    )
    real_row = summarize_samples(
        **common,
        token_count_source="server_usage",
        metrics_are_real=True,
        gpu_run_confirmed=True,
    )
    assert mock_row["publishable"] is False
    assert real_row["publishable"] is True
    assert real_row["latency_p95_ms"] == 100
