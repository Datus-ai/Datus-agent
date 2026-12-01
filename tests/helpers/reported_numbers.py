"""Read complete numeric values from product reports for source-oracle assertions."""

import re
from decimal import Decimal

_NUMBER = re.compile(r"(?<![\w.+−-])[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[Ee][+-]?\d+)?(?!\w)")


def reported_numbers(text: str) -> set[Decimal]:
    return {Decimal(value.replace(",", "").replace("−", "-")) for value in _NUMBER.findall(text)}
