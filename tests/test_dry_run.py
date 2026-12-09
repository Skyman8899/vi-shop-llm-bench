from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from bench.cli import main
from bench.runner import RunConfig, run_benchmark

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = ROOT / "data" / "products_vi.jsonl"


def test_dry_run_cli_writes_labeled_mock_output(tmp_path: Path):
    output = tmp_path / "out"
    code = main(
        [
            "run",
            "--dry-run",
            "--output-dir",
            str(output),
            "--products",
            str(PRODUCTS),
        ]
    )
    assert code == 0
    meta = json.loads((output / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["backend"] == "mock"
    assert meta["metrics_are_real"] is False
    assert meta["gpu_run_confirmed"] is False
    assert meta["dry_run"] is True
    assert "Mock/dry-run" in meta["disclaimer"]
    assert meta["n_products"] == 2
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics
    assert all(row["publishable"] is False for row in metrics)
    assert all(row["token_count_source"] == "char_div_4_estimate" for row in metrics)
    samples = (output / "samples.jsonl").read_text(encoding="utf-8").strip().splitlines()
    # 2 products x 3 tasks x 1 model x batch size 1
    assert len(samples) == 6
    first = json.loads(samples[0])
    assert first["quality"]["passed"] is True
    assert first["backend"] == "mock"
    banner = (output / "READ_ME_FIRST.txt").read_text(encoding="utf-8")
    assert "metrics_are_real=false" in banner
    header = (output / "metrics.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert "throughput_completion_tok_s" in header
    assert "publishable" in header


def test_explicit_mock_can_cover_two_batch_sizes(tmp_path: Path):
    result = run_benchmark(
        RunConfig(
            products_path=PRODUCTS,
            output_dir=tmp_path / "batches",
            backend_name="mock",
            base_url="",
            api_key="",
            model_keys=["qwen2.5-7b-instruct"],
            task_keys=["titles"],
            batch_sizes=[1, 2],
            limit=4,
            temperature=0.2,
            top_p=0.9,
            seed=1,
            timeout_s=5,
            overwrite=False,
            hardware_note=None,
            image_ref=None,
            dry_run=False,
            gpu_run_confirmed=True,  # forced off because the backend is mock
        )
    )
    assert result.exit_code == 0
    assert result.meta["gpu_run_confirmed"] is False
    assert len(result.samples) == 8  # 4 products x 1 task x 2 batch sizes
    assert {row["batch_size"] for row in result.metrics} == {1, 2}
    assert all(row["n_requests"] == 4 for row in result.metrics)


def test_module_help_and_validate_and_shell_dry_run(tmp_path: Path):
    help_run = subprocess.run(
        [sys.executable, "-m", "bench", "validate-data", str(PRODUCTS)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "30 synthetic products" in help_run.stdout
    listed = subprocess.run(
        [sys.executable, "-m", "bench", "list-models", "--default", "--keys-only"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert listed.stdout.strip().splitlines() == [
        "qwen2.5-7b-instruct",
        "qwen3-8b",
        "seallms-v3-7b-chat",
    ]
    output = tmp_path / "shell"
    shell = subprocess.run(
        [
            "bash",
            "scripts/run_amd_cloud.sh",
            "--dry-run",
            "--output-dir",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "metrics_are_real=false" in shell.stdout
    meta = json.loads((output / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["metrics_are_real"] is False


def test_readme_keeps_the_results_table_pending():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Pending — will be filled after runs on AMD Developer Cloud" in readme
    assert "synthetic" in readme.lower()
    # The shipped README must not contain a filled metric row.
    assert "publishable" in readme
    assert "| pending | pending | pending | pending |" in readme
