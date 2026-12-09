"""Load the synthetic Vietnamese product JSONL."""

from __future__ import annotations

import json
from pathlib import Path

CATEGORIES = ("handmade", "dried_food", "clothing", "cosmetics")
PLATFORMS = ("Shopee", "TikTok Shop", "Facebook")
CATEGORY_VI = {
    "handmade": "đồ thủ công",
    "dried_food": "thực phẩm sấy và khô",
    "clothing": "quần áo và phụ kiện",
    "cosmetics": "mỹ phẩm",
}

REQUIRED_FIELDS = (
    "id",
    "name",
    "category",
    "attributes",
    "price_vnd",
    "target_platform",
    "synthetic",
)


class DataError(ValueError):
    """The product file is not usable."""


def load_products(path: str | Path) -> list[dict]:
    """Load JSONL products. Raise DataError if any row is structurally invalid."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DataError(f"product file not found: {file_path}")
    raw = file_path.read_text(encoding="utf-8")
    if not raw.strip():
        raise DataError(f"product file is empty: {file_path}")

    products: list[dict] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON ({exc.msg})")
            continue
        row_errors = _structural_errors(row, line_no)
        if row_errors:
            errors.extend(row_errors)
            continue
        if row["id"] in seen_ids:
            errors.append(f"line {line_no}: duplicate id {row['id']!r}")
            continue
        seen_ids.add(row["id"])
        products.append(row)

    if errors:
        preview = "\n".join(errors[:20])
        extra = f"\n... {len(errors) - 20} more" if len(errors) > 20 else ""
        raise DataError(f"{file_path} has {len(errors)} problem(s):\n{preview}{extra}")
    if not products:
        raise DataError(f"product file has no rows: {file_path}")
    return products


def synthetic_problems(products: list[dict]) -> list[str]:
    """Rows that are structurally valid but not marked synthetic."""
    problems = []
    for product in products:
        if product.get("synthetic") is not True:
            problems.append(f"{product.get('id')}: synthetic is not true")
    return problems


def _structural_errors(row: object, line_no: int) -> list[str]:
    prefix = f"line {line_no}"
    if not isinstance(row, dict):
        return [f"{prefix}: row must be a JSON object"]
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in row:
            errors.append(f"{prefix}: missing {field}")
    if errors:
        return errors

    product_id = row["id"]
    if not isinstance(product_id, str) or not product_id.strip():
        errors.append(f"{prefix}: id must be a non-empty string")
    name = row["name"]
    if not isinstance(name, str) or not name.strip():
        errors.append(f"{prefix}: name must be a non-empty string")
    if row["category"] not in CATEGORIES:
        errors.append(
            f"{prefix}: category must be one of {', '.join(CATEGORIES)}"
        )
    if row["target_platform"] not in PLATFORMS:
        errors.append(
            f"{prefix}: target_platform must be one of {', '.join(PLATFORMS)}"
        )
    price = row["price_vnd"]
    if isinstance(price, bool) or not isinstance(price, int):
        errors.append(f"{prefix}: price_vnd must be an integer")
    elif not 1_000 <= price <= 50_000_000:
        errors.append(f"{prefix}: price_vnd {price} is outside 1000..50000000")
    if not isinstance(row["synthetic"], bool):
        errors.append(f"{prefix}: synthetic must be a boolean")

    attributes = row["attributes"]
    if not isinstance(attributes, dict) or len(attributes) < 3:
        errors.append(f"{prefix}: attributes must be an object with at least 3 fields")
    else:
        for key, value in attributes.items():
            if not isinstance(key, str) or not key.strip():
                errors.append(f"{prefix}: attribute key must be a non-empty string")
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{prefix}: attribute {key!r} must be a non-empty string"
                )
    return errors
