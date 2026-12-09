"""Write run metadata, metrics, and samples for later human review."""

from __future__ import annotations

import csv
import json
from pathlib import Path


METRIC_FIELDS = (
    "model_key",
    "hf_id",
    "task",
    "batch_size",
    "n_requests",
    "n_success",
    "n_errors",
    "prompt_tokens",
    "completion_tokens",
    "token_count_source",
    "makespan_s",
    "throughput_completion_tok_s",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_mean_ms",
    "quality_pass_rate",
    "diacritics_pass_rate",
    "length_pass_rate",
    "attribute_pass_rate",
    "banned_pass_rate",
    "metrics_are_real",
    "gpu_run_confirmed",
    "publishable",
)

QUALITY_FIELDS = (
    "product_id",
    "model_key",
    "task",
    "batch_size",
    "error",
    "passed",
    "notes",
    "diacritics_ratio",
    "diacritics_pass",
    "char_len",
    "length_pass",
    "title_count",
    "attribute_coverage",
    "attribute_pass",
    "name_pass",
    "name_exact",
    "price_pass",
    "banned_pass",
    "banned_hits",
    "latency_ms",
    "completion_tokens",
    "token_count_source",
)


def write_run(output_dir: Path, meta: dict, metrics: list[dict], samples: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(output_dir / "metrics.csv", METRIC_FIELDS, metrics)
    quality_rows = [_quality_row(sample) for sample in samples]
    _write_csv(output_dir / "quality_summary.csv", QUALITY_FIELDS, quality_rows)
    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    (output_dir / "READ_ME_FIRST.txt").write_text(
        _banner(meta, metrics),
        encoding="utf-8",
    )


def _quality_row(sample: dict) -> dict:
    quality = sample["quality"]
    return {
        "product_id": sample["product_id"],
        "model_key": sample["model_key"],
        "task": sample["task"],
        "batch_size": sample["batch_size"],
        "error": sample.get("error") or "",
        "passed": quality["passed"],
        "notes": "|".join(quality["notes"]),
        "diacritics_ratio": quality["diacritics_ratio"],
        "diacritics_pass": quality["diacritics_pass"],
        "char_len": quality["char_len"],
        "length_pass": quality["length_pass"],
        "title_count": "" if quality["title_count"] is None else quality["title_count"],
        "attribute_coverage": quality["attribute_coverage"],
        "attribute_pass": quality["attribute_pass"],
        "name_pass": quality["name_pass"],
        "name_exact": quality["name_exact"],
        "price_pass": quality["price_pass"],
        "banned_pass": quality["banned_pass"],
        "banned_hits": "|".join(quality["banned_hits"]),
        "latency_ms": sample["latency_ms"],
        "completion_tokens": sample["completion_tokens"],
        "token_count_source": sample["token_count_source"],
    }


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    # utf-8-sig so Excel on Windows shows Vietnamese diacritics.
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fields})


def _csv_value(value: object) -> object:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    if value is None:
        return ""
    return value


def _banner(meta: dict, metrics: list[dict]) -> str:
    publishable = sum(1 for row in metrics if row.get("publishable"))
    lines = [
        "vi-shop-llm-bench output",
        f"backend={meta.get('backend')}",
        f"metrics_are_real={str(meta.get('metrics_are_real')).lower()}",
        f"gpu_run_confirmed={str(meta.get('gpu_run_confirmed')).lower()}",
        f"publishable_metric_rows={publishable} of {len(metrics)}",
        "",
        meta.get("disclaimer", ""),
        "",
        "Paste a row into the README results table only when publishable is true,",
        "and only after you have read host_rocminfo.txt (when present) and confirmed",
        "the machine is the GPU you mean to report. Dry-run numbers stay off that table.",
        "",
    ]
    return "\n".join(lines)
