"""Command line for the shop-copy benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bench import __version__
from bench.data import load_products, synthetic_problems
from bench.models import MODELS, default_models, get_model, vllm_serve_args
from bench.prompts import TASK_ORDER
from bench.protocol import (
    DEFAULT_MAX_MODEL_LEN,
    SEED,
    TEMPERATURE,
    TOP_P,
)
from bench.runner import RunConfig, run_benchmark

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRODUCTS = ROOT / "data" / "products_vi.jsonl"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass
    parser = argparse.ArgumentParser(
        prog="bench",
        description=(
            "Benchmark open-weight instruction models on Vietnamese shop "
            "product descriptions. GPU numbers are produced only by a live "
            "vLLM server; --dry-run uses a mock backend."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="generate copy and write metrics")
    run_parser.add_argument("--products", type=Path, default=DEFAULT_PRODUCTS)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument(
        "--backend",
        choices=("mock", "openai"),
        default="openai",
        help="openai talks to vLLM. Ignored when --dry-run is set.",
    )
    run_parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run_parser.add_argument("--api-key", default="EMPTY")
    run_parser.add_argument(
        "--models",
        default="",
        help="Comma-separated catalog keys. Default: enabled models, or one model on dry-run.",
    )
    run_parser.add_argument(
        "--tasks",
        default="",
        help=f"Comma-separated tasks ({', '.join(TASK_ORDER)}). Default: all.",
    )
    run_parser.add_argument(
        "--batch-sizes",
        default="",
        help="Comma-separated client concurrency levels. Default: 1,4,8 (dry-run: 1).",
    )
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    run_parser.add_argument("--top-p", type=float, default=TOP_P)
    run_parser.add_argument("--seed", type=int, default=SEED)
    run_parser.add_argument("--timeout", type=float, default=180.0)
    run_parser.add_argument("--overwrite", action="store_true")
    run_parser.add_argument("--hardware-note", default=None)
    run_parser.add_argument("--image-ref", default=None)
    run_parser.add_argument(
        "--gpu-run-confirmed",
        action="store_true",
        help="Set only when scripts/run_amd_cloud.sh --gpu saw /dev/kfd. Forced off for mock.",
    )

    list_parser = sub.add_parser("list-models", help="print the model catalog")
    list_parser.add_argument("--default", action="store_true")
    list_parser.add_argument("--keys-only", action="store_true")

    validate_parser = sub.add_parser("validate-data", help="check the product JSONL")
    validate_parser.add_argument("path", type=Path, nargs="?", default=DEFAULT_PRODUCTS)

    args_parser = sub.add_parser(
        "vllm-args",
        help="print vLLM server arguments, one per line",
    )
    args_parser.add_argument("key")
    args_parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "list-models":
            return _cmd_list_models(args)
        if args.command == "validate-data":
            return _cmd_validate(args)
        if args.command == "vllm-args":
            return _cmd_vllm_args(args)
    except (FileExistsError, ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"error: unhandled command {args.command}", file=sys.stderr)
    return 2


def _cmd_run(args: argparse.Namespace) -> int:
    from bench.data import DataError

    config = RunConfig(
        products_path=args.products,
        output_dir=args.output_dir,
        backend_name="mock" if args.dry_run else args.backend,
        base_url=args.base_url,
        api_key=args.api_key,
        model_keys=_split_csv(args.models),
        task_keys=_split_csv(args.tasks),
        batch_sizes=[int(item) for item in _split_csv(args.batch_sizes)],
        limit=args.limit,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        timeout_s=args.timeout,
        overwrite=args.overwrite,
        hardware_note=args.hardware_note,
        image_ref=args.image_ref,
        dry_run=args.dry_run,
        gpu_run_confirmed=args.gpu_run_confirmed,
    )
    try:
        result = run_benchmark(config)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    meta = result.meta
    print(f"backend={meta['backend']} metrics_are_real={str(meta['metrics_are_real']).lower()}")
    print(meta["disclaimer"])
    print(f"wrote {len(result.samples)} samples and {len(result.metrics)} metric rows to {result.output_dir}")
    for row in result.metrics:
        throughput = row["throughput_completion_tok_s"]
        throughput_text = "n/a" if throughput is None else f"{throughput:.2f}"
        print(
            f"  {row['model_key']} task={row['task']} batch={row['batch_size']} "
            f"success={row['n_success']}/{row['n_requests']} "
            f"tok/s={throughput_text} publishable={str(row['publishable']).lower()}"
        )
    return result.exit_code


def _cmd_list_models(args: argparse.Namespace) -> int:
    models = default_models() if args.default else list(MODELS)
    if args.keys_only:
        for model in models:
            print(model.key)
        return 0
    for model in models:
        flags = []
        if model.enabled_by_default:
            flags.append("default")
        if model.gated:
            flags.append("gated")
        if model.cpu_smoke_only:
            flags.append("cpu-smoke")
        if model.runtime_uncertain:
            flags.append("runtime-uncertain")
        flag_text = ",".join(flags) if flags else "-"
        print(f"{model.key}\t{model.hf_id}\t{flag_text}\t{model.license_note}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from bench.data import DataError

    try:
        products = load_products(args.path)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    problems = synthetic_problems(products)
    if problems:
        print("error: dataset must be marked synthetic:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 2
    print(f"ok: {len(products)} synthetic products in {args.path}")
    return 0


def _cmd_vllm_args(args: argparse.Namespace) -> int:
    get_model(args.key)
    for item in vllm_serve_args(args.key, max_model_len=args.max_model_len):
        print(item)
    return 0


def _split_csv(value: str) -> list[str]:
    if not value.strip():
        return []
    return [part.strip() for part in value.split(",") if part.strip()]
