"""Vietnamese prompt templates for shop product copy.

The length numbers in the brief are the writing target. Automatic gates in
`bench.quality` are wider, so slightly short or long answers are kept for
human review and only far outliers fail the screen.
"""

from __future__ import annotations

from dataclasses import dataclass

from bench.data import CATEGORY_VI
from bench.formatting import format_vnd

SYSTEM_PROMPT = """Bạn viết nội dung đăng bán cho shop online nhỏ ở Việt Nam.
Bạn chỉ dùng dữ liệu trong tin nhắn của người dùng.
Bạn viết tiếng Việt có dấu đầy đủ.
Bạn giữ giọng rõ, cụ thể, lịch sự.
Bạn bỏ qua thông tin không có sẵn thay vì đoán.
Bạn không tạo chứng nhận, không tạo số liệu bán hàng, và không hứa công dụng y tế."""


@dataclass(frozen=True)
class TaskSpec:
    key: str
    max_tokens: int
    min_chars: int
    max_chars: int
    min_diacritics_ratio: float
    min_attribute_coverage: float
    require_price: bool
    title_count: int | None = None
    title_min_chars: int | None = None
    title_max_chars: int | None = None


TASKS: dict[str, TaskSpec] = {
    "shopee": TaskSpec(
        key="shopee",
        max_tokens=512,
        min_chars=120,
        max_chars=3000,
        min_diacritics_ratio=0.08,
        min_attribute_coverage=0.6,
        require_price=True,
    ),
    "social": TaskSpec(
        key="social",
        max_tokens=320,
        min_chars=60,
        max_chars=1000,
        min_diacritics_ratio=0.08,
        min_attribute_coverage=0.5,
        require_price=True,
    ),
    "titles": TaskSpec(
        key="titles",
        max_tokens=320,
        min_chars=40,
        max_chars=1500,
        min_diacritics_ratio=0.06,
        min_attribute_coverage=0.2,
        require_price=False,
        title_count=5,
        title_min_chars=12,
        title_max_chars=160,
    ),
}

TASK_ORDER = ("shopee", "social", "titles")


def get_task(key: str) -> TaskSpec:
    try:
        return TASKS[key]
    except KeyError as exc:
        known = ", ".join(TASK_ORDER)
        raise KeyError(f"unknown task {key!r}. Known tasks: {known}") from exc


def product_fact_block(product: dict) -> str:
    category = product["category"]
    category_vi = CATEGORY_VI.get(category, category)
    lines = [
        f"Mã mẫu: {product['id']}",
        f"Tên sản phẩm: {product['name']}",
        f"Danh mục: {category_vi} ({category})",
        (
            f"Giá: {format_vnd(product['price_vnd'])} đồng "
            f"({product['price_vnd']} VND)"
        ),
        f"Kênh chính: {product['target_platform']}",
        "Thuộc tính:",
    ]
    for key, value in product["attributes"].items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


def build_user_prompt(task: TaskSpec, product: dict) -> str:
    facts = product_fact_block(product)
    platform = product["target_platform"]
    if task.key == "shopee":
        brief = f"""Hãy viết mô tả sản phẩm kiểu Shopee từ dữ liệu dưới đây. Kênh chính của shop là {platform}.

Yêu cầu:
- Viết tiếng Việt có dấu.
- Mở đầu bằng đúng tên sản phẩm.
- Viết 5 đến 7 gạch đầu dòng. Mỗi dòng một thông tin có trong dữ liệu (giá hoặc thuộc tính).
- Kết lại bằng một đoạn ngắn, giọng người bán shop nhỏ, mời khách nhắn tin.
- Độ dài khoảng 400 đến 900 ký tự.
- Giữ nguyên các thông tin đã cho. Không thêm xuất xứ, chứng nhận, số lượt bán hay công dụng mới.
- Không hứa công dụng y tế."""
    elif task.key == "social":
        brief = f"""Hãy viết một bài bán hàng ngắn để đăng Facebook hoặc TikTok. Kênh chính của sản phẩm là {platform}.

Yêu cầu:
- Viết 2 đến 4 câu, tiếng Việt có dấu.
- Có đúng tên sản phẩm và giá.
- Có một câu mời nhắn tin hoặc chốt đơn.
- Không hashtag.
- Dưới 500 ký tự.
- Không thêm công dụng y tế hoặc chứng nhận."""
    elif task.key == "titles":
        brief = f"""Hãy đưa ra đúng 5 tiêu đề cho sản phẩm. Kênh chính của shop là {platform}.

Yêu cầu:
- Mỗi tiêu đề một dòng, đánh số từ 1 đến 5.
- Không viết câu dẫn và không viết chú thích.
- Mỗi tiêu đề khoảng 35 đến 110 ký tự, tiếng Việt có dấu.
- Tiêu đề bám tên sản phẩm và một điểm có trong dữ liệu (giá, chất liệu, khối lượng hoặc nơi làm).
- Không hashtag."""
    else:
        raise KeyError(f"no template for task {task.key}")
    return f"{brief}\n\nDữ liệu:\n{facts}"


def build_messages(task: TaskSpec, product: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(task, product)},
    ]
