"""Small text helpers shared by prompts, the mock backend, and checks."""

from __future__ import annotations


def format_vnd(amount: int) -> str:
    """Format an integer VND amount with dot thousands separators (159000 -> 159.000)."""
    return f"{amount:,}".replace(",", ".")


def price_forms(amount: int) -> tuple[str, ...]:
    dotted = format_vnd(amount)
    return (
        str(amount),
        dotted,
        dotted.replace(".", " "),
        dotted.replace(".", ","),
    )


def price_present(text: str, amount: int) -> bool:
    return any(form in text for form in price_forms(amount))
