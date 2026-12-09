"""Generation backends.

`mock` builds a local placeholder so CI can exercise prompts, checks, and
exports without weights or a GPU. Its timings are not inference measurements.

`openai` talks to a vLLM OpenAI-compatible server. Token counts come from the
server `usage` field when it is present.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from bench.formatting import format_vnd
from bench.models import ModelSpec
from bench.prompts import TaskSpec


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    token_count_source: str
    latency_ms: float
    error: str | None = None
    finish_reason: str | None = None
    raw_usage: dict | None = None


@dataclass
class Job:
    model: ModelSpec
    task: TaskSpec
    product: dict
    messages: list[dict[str, str]]
    temperature: float
    top_p: float
    seed: int
    timeout_s: float


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


class MockBackend:
    """Deterministic placeholder. Does not load a model."""

    name = "mock"
    metrics_are_real = False

    def generate_many(self, jobs: list[Job], concurrency: int) -> tuple[list[Generation], float]:
        return _run_concurrent(self.generate, jobs, concurrency)

    def generate(self, job: Job) -> Generation:
        started = time.perf_counter()
        try:
            text = render_mock(job.task.key, job.product)
            error = None
        except Exception as exc:  # pragma: no cover - defensive
            text = ""
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - started) * 1000.0
        prompt_text = "\n".join(message["content"] for message in job.messages)
        return Generation(
            text=text,
            prompt_tokens=_estimate_tokens(prompt_text),
            completion_tokens=_estimate_tokens(text) if text else 0,
            token_count_source="char_div_4_estimate",
            latency_ms=latency_ms,
            error=error,
            finish_reason="mock",
        )


class OpenAICompatBackend:
    """HTTP client for `/v1/chat/completions` (vLLM)."""

    name = "openai"
    metrics_are_real = True

    def __init__(self, base_url: str, api_key: str = "EMPTY"):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def generate_many(self, jobs: list[Job], concurrency: int) -> tuple[list[Generation], float]:
        return _run_concurrent(self.generate, jobs, concurrency)

    def generate(self, job: Job) -> Generation:
        url = f"{self.base_url}/chat/completions"
        body: dict = {
            "model": job.model.hf_id,
            "messages": job.messages,
            "temperature": job.temperature,
            "top_p": job.top_p,
            "max_tokens": job.task.max_tokens,
            "seed": job.seed,
        }
        if job.model.request_extra:
            body.update(job.model.request_extra)
        payload = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=job.timeout_s) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            latency_ms = (time.perf_counter() - started) * 1000.0
            return _failed(latency_ms, f"HTTP {exc.code}: {detail}")
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return _failed(latency_ms, f"{type(exc).__name__}: {exc}")
        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return _failed(latency_ms, f"invalid JSON response: {exc}")
        try:
            choice = parsed["choices"][0]
            message = choice.get("message") or {}
            text = _message_text(message.get("content"))
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            return _failed(latency_ms, f"unexpected response shape: {exc}")
        usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else None
        if usage and "completion_tokens" in usage and "prompt_tokens" in usage:
            prompt_tokens = int(usage["prompt_tokens"])
            completion_tokens = int(usage["completion_tokens"])
            source = "server_usage"
        else:
            prompt_text = "\n".join(message["content"] for message in job.messages)
            prompt_tokens = _estimate_tokens(prompt_text)
            completion_tokens = _estimate_tokens(text) if text else 0
            source = "char_div_4_estimate"
        return Generation(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            token_count_source=source,
            latency_ms=latency_ms,
            finish_reason=None if finish is None else str(finish),
            raw_usage=usage,
        )


def render_mock(task_key: str, product: dict) -> str:
    """Placeholder copy that satisfies the automatic screens.

    The wording is intentionally marked giả lập. Real model prompts do not
    ask for that phrase.
    """
    name = product["name"]
    price = format_vnd(product["price_vnd"])
    platform = product["target_platform"]
    attributes = list(product["attributes"].items())
    attr_lines = [f"- {key}: {value}" for key, value in attributes]
    if task_key == "shopee":
        closer = (
            f"{name} là bản nháp giả lập để kiểm tra pipeline, đăng gợi ý cho {platform}. "
            f"Bạn xem các ý trên, đối chiếu giá {price} đồng ({product['price_vnd']} VND) "
            "rồi nhắn shop nếu muốn giữ mẫu. Phần mô tả chỉ nhắc dữ liệu đã kê."
        )
        return "\n".join(
            [
                name,
                "",
                f"- Giá niêm yết: {price} đồng.",
                *attr_lines,
                "",
                closer,
            ]
        )
    if task_key == "social":
        details = ", ".join(f"{key} {value}" for key, value in attributes)
        return (
            f"{name} đang có giá {price} đồng trên {platform}. "
            f"Điểm chính: {details}. "
            "Đây là bản nháp giả lập để kiểm tra pipeline, mô tả đúng dữ liệu đã cho. "
            f"Nhắn tin để shop giữ {name} giúp bạn nhé."
        )
    if task_key == "titles":
        first = attributes[0][1]
        second = attributes[1][1] if len(attributes) > 1 else platform
        lines = [
            f"1. {name} giá {price} đồng",
            f"2. {name} — {second}",
            f"3. Mua {name} trên {platform}",
            f"4. {name} | {first}",
            f"5. {name} cho shop nhỏ, bản nháp giả lập",
        ]
        return "\n".join(lines)
    raise KeyError(f"no mock text for task {task_key}")


def _failed(latency_ms: float, error: str) -> Generation:
    return Generation(
        text="",
        prompt_tokens=0,
        completion_tokens=0,
        token_count_source="none",
        latency_ms=latency_ms,
        error=error,
    )


def _run_concurrent(fn, jobs: list[Job], concurrency: int) -> tuple[list[Generation], float]:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    results: list[Generation | None] = [None] * len(jobs)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(fn, job): index for index, job in enumerate(jobs)}
        for future in as_completed(futures):
            index = futures[future]
            results[index] = future.result()
    makespan_s = time.perf_counter() - started
    completed: list[Generation] = []
    for result in results:
        if result is None:
            raise RuntimeError("a generation job did not return")
        completed.append(result)
    return completed, makespan_s
