from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from bench.runner import RunConfig, run_benchmark

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = ROOT / "data" / "products_vi.jsonl"


class _Recorder(BaseHTTPRequestHandler):
    seen: list[dict] = []
    status = 200
    usage: dict | None = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).seen.append(body)
        if self.status != 200:
            payload = json.dumps({"error": "nope"}).encode("utf-8")
            self.send_response(self.status)
        else:
            content = "Nến thử nghiệm."
            response = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            }
            if self.usage is not None:
                response["usage"] = self.usage
            payload = json.dumps(response).encode("utf-8")
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt: str, *args) -> None:
        return


def _serve(handler: type[BaseHTTPRequestHandler]):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _run(tmp_path: Path, base_url: str, model_key: str, gpu: bool):
    return run_benchmark(
        RunConfig(
            products_path=PRODUCTS,
            output_dir=tmp_path / "live",
            backend_name="openai",
            base_url=base_url,
            api_key="EMPTY",
            model_keys=[model_key],
            task_keys=["social"],
            batch_sizes=[1],
            limit=1,
            temperature=0.2,
            top_p=0.9,
            seed=1,
            timeout_s=5,
            overwrite=True,
            hardware_note="unit-test server",
            image_ref=None,
            dry_run=False,
            gpu_run_confirmed=gpu,
        )
    )


def test_openai_backend_records_server_usage(tmp_path: Path):
    handler = type("OkHandler", (_Recorder,), {"seen": [], "status": 200, "usage": _Recorder.usage})
    server = _serve(handler)
    try:
        port = server.server_address[1]
        result = _run(tmp_path, f"http://127.0.0.1:{port}/v1", "qwen3-8b", gpu=True)
    finally:
        server.shutdown()
    assert result.exit_code == 0
    assert result.meta["metrics_are_real"] is True
    row = result.metrics[0]
    assert row["prompt_tokens"] == 11
    assert row["completion_tokens"] == 7
    assert row["token_count_source"] == "server_usage"
    assert row["publishable"] is True
    body = handler.seen[0]
    assert body["model"] == "Qwen/Qwen3-8B"
    assert body["seed"] == 1
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert result.samples[0]["text"] == "Nến thử nghiệm."


def test_missing_usage_is_not_a_publishable_gpu_row(tmp_path: Path):
    handler = type("NoUsage", (_Recorder,), {"seen": [], "status": 200, "usage": None})
    server = _serve(handler)
    try:
        port = server.server_address[1]
        result = _run(tmp_path, f"http://127.0.0.1:{port}/v1", "qwen2.5-7b-instruct", gpu=True)
    finally:
        server.shutdown()
    assert result.metrics[0]["token_count_source"] == "char_div_4_estimate"
    assert result.metrics[0]["metrics_are_real"] is False
    assert result.metrics[0]["publishable"] is False


def test_http_error_fails_the_run(tmp_path: Path):
    handler = type("Boom", (_Recorder,), {"seen": [], "status": 503, "usage": None})
    server = _serve(handler)
    try:
        port = server.server_address[1]
        result = _run(tmp_path, f"http://127.0.0.1:{port}/v1", "qwen2.5-7b-instruct", gpu=False)
    finally:
        server.shutdown()
    assert result.exit_code == 1
    assert result.metrics[0]["n_errors"] == 1
    assert result.samples[0]["error"]
    assert result.metrics[0]["publishable"] is False
