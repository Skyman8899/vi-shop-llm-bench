from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.data import (
    CATEGORIES,
    PLATFORMS,
    DataError,
    load_products,
    synthetic_problems,
)

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = ROOT / "data" / "products_vi.jsonl"


def test_shipped_catalog_shape():
    products = load_products(PRODUCTS)
    assert len(products) == 30
    assert synthetic_problems(products) == []
    assert len({product["id"] for product in products}) == 30
    assert set(product["category"] for product in products) == set(CATEGORIES)
    assert set(product["target_platform"] for product in products) == set(PLATFORMS)
    assert sum(product["category"] == "handmade" for product in products) == 8
    assert sum(product["category"] == "dried_food" for product in products) == 8
    assert sum(product["category"] == "clothing" for product in products) == 7
    assert sum(product["category"] == "cosmetics" for product in products) == 7
    for platform in PLATFORMS:
        assert sum(product["target_platform"] == platform for product in products) == 10
    for product in products:
        assert product["synthetic"] is True
        assert product["price_vnd"] > 0
        assert len(product["attributes"]) >= 3
        assert all(isinstance(value, str) and value.strip() for value in product["attributes"].values())


def test_loader_rejects_bad_row(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps({"id": "x", "name": "Áo", "category": "nope"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DataError):
        load_products(path)


def test_loader_rejects_duplicate_ids(tmp_path: Path):
    row = {
        "id": "sp-001",
        "name": "Nến thơm Nhà Mơ",
        "category": "handmade",
        "attributes": {"chất liệu": "sáp", "mùi": "bưởi", "nơi làm": "Đà Nẵng"},
        "price_vnd": 10000,
        "target_platform": "Shopee",
        "synthetic": True,
    }
    path = tmp_path / "dup.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(DataError, match="duplicate"):
        load_products(path)


def test_synthetic_flag_is_reported_separately(tmp_path: Path):
    row = {
        "id": "sp-001",
        "name": "Nến thơm Nhà Mơ",
        "category": "handmade",
        "attributes": {"chất liệu": "sáp", "mùi": "bưởi", "nơi làm": "Đà Nẵng"},
        "price_vnd": 10000,
        "target_platform": "Shopee",
        "synthetic": False,
    }
    path = tmp_path / "realish.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    products = load_products(path)
    assert synthetic_problems(products) == ["sp-001: synthetic is not true"]
