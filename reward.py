"""The reward function: correctness defined in code, not in labels.

This is the entire task definition. Three tiers:

  0.0  — output does not parse as JSON at all
  0.5  — parses, but violates the schema (wrong type, bad enum,
         missing required field)
  1.0  — parses AND matches the schema

The 0.5 middle tier matters: without it, valid JSON with one wrongly
typed field would score the same as garbage, and training would lose the
signal that structural validity is already progress worth climbing toward.
"""

import json
import re

REQUIRED_FIELDS = {
    "vendor": str,
    "date": str,
    "amount": (int, float),
    "currency": str,
}
CURRENCY_ENUM = {"USD", "EUR", "GBP", "INR"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate(obj):
    """Return a list of schema violations (empty == schema-valid)."""
    errors = []
    if not isinstance(obj, dict):
        return ["top-level value is not an object"]
    for name, expected in REQUIRED_FIELDS.items():
        if name not in obj:
            errors.append(f"missing required field '{name}'")
            continue
        value = obj[name]
        if isinstance(value, bool) or not isinstance(value, expected):
            errors.append(f"field '{name}' has wrong type "
                          f"({type(value).__name__})")
    if isinstance(obj.get("date"), str) and not DATE_RE.match(obj["date"]):
        errors.append("field 'date' is not ISO formatted (YYYY-MM-DD)")
    if isinstance(obj.get("currency"), str) and obj["currency"] not in CURRENCY_ENUM:
        errors.append(f"field 'currency' not in {sorted(CURRENCY_ENUM)}")
    extras = set(obj) - set(REQUIRED_FIELDS)
    if extras:
        errors.append(f"unexpected fields: {sorted(extras)}")
    return errors


def reward(text):
    """Tiered reward for one completion string."""
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return 0.0
    return 1.0 if not validate(obj) else 0.5
