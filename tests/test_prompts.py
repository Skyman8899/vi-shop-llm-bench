from __future__ import annotations

from pathlib import Path

from bench.data import load_products
from bench.formatting import format_vnd
from bench.prompts import SYSTEM_PROMPT, TASK_ORDER, build_messages, get_task

ROOT = Path(__file__).resolve().parents[1]


def test_each_task_includes_facts_and_vietnamese_instruction():
    product = load_products(ROOT / "data" / "products_vi.jsonl")[0]
    assert "tiếng Việt" in SYSTEM_PROMPT
    seen_user = set()
    for key in TASK_ORDER:
        task = get_task(key)
        messages = build_messages(task, product)
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[0]["content"] == SYSTEM_PROMPT
        user = messages[1]["content"]
        seen_user.add(user)
        assert product["name"] in user
        assert format_vnd(product["price_vnd"]) in user
        assert str(product["price_vnd"]) in user
        assert product["target_platform"] in user
        for value in product["attributes"].values():
            assert value in user
        assert "chữa khỏi" not in user
        assert "100% hiệu quả" not in user
    assert len(seen_user) == 3


def test_templates_cover_the_three_requested_assets():
    product = load_products(ROOT / "data" / "products_vi.jsonl")[0]
    shopee = build_messages(get_task("shopee"), product)[1]["content"]
    social = build_messages(get_task("social"), product)[1]["content"]
    titles = build_messages(get_task("titles"), product)[1]["content"]
    assert "gạch đầu dòng" in shopee
    assert "Facebook hoặc TikTok" in social
    assert "đúng 5 tiêu đề" in titles
