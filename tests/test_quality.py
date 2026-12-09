from __future__ import annotations

from pathlib import Path

from bench.backends import render_mock
from bench.data import load_products
from bench.prompts import get_task
from bench.quality import check_quality, diacritics_ratio, find_banned_claims

ROOT = Path(__file__).resolve().parents[1]


def test_diacritics_ratio_separates_vietnamese_from_english():
    vietnamese = diacritics_ratio("Mít sấy dẻo không tẩm đường, vị ngọt tự nhiên ở Đắk Lắk.")
    english = diacritics_ratio("Dried mango snack, no added sugar, ships tomorrow.")
    assert vietnamese > 0.15
    assert english == 0


def test_banned_claims_ignore_nearby_negation():
    assert "cure_claim" in find_banned_claims("Sản phẩm này chữa khỏi bệnh nhanh.")
    assert find_banned_claims("Sản phẩm không chữa bệnh.") == []
    assert "absolute_effect" in find_banned_claims("Công dụng 100% hiệu quả sau ba ngày.")
    assert "miracle_drug" in find_banned_claims("Đây là thần dược cho da.")
    assert find_banned_claims("Mít sấy dẻo, ngọt dịu, đóng gói 200 g.") == []


def test_attribute_and_length_checks_on_a_shopee_pass():
    product = load_products(ROOT / "data" / "products_vi.jsonl")[0]
    text = render_mock("shopee", product)
    result = check_quality(get_task("shopee"), product, text)
    assert result.passed, result.notes
    assert result.price_pass
    assert result.name_exact
    assert result.attribute_coverage == 1


def test_short_unaccented_text_fails_the_social_screen():
    product = load_products(ROOT / "data" / "products_vi.jsonl")[0]
    result = check_quality(get_task("social"), product, "Buy now. Great price.")
    assert not result.passed
    assert "diacritics" in result.notes
    assert "name" in result.notes


def test_mock_copy_passes_for_every_shipped_product():
    products = load_products(ROOT / "data" / "products_vi.jsonl")
    assert len(products) == 30
    for product in products:
        for task_key in ("shopee", "social", "titles"):
            text = render_mock(task_key, product)
            result = check_quality(get_task(task_key), product, text)
            assert result.passed, (product["id"], task_key, result.notes, text)


def test_title_count_must_be_five():
    product = load_products(ROOT / "data" / "products_vi.jsonl")[0]
    text = "\n".join(
        [
            f"1. {product['name']} giá tốt hôm nay",
            f"2. {product['name']} cho shop nhỏ",
        ]
    )
    result = check_quality(get_task("titles"), product, text)
    assert "title_count" in result.notes
