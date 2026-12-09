"""Read pressure metadata from current and legacy benchmark records."""

from typing import Any, Mapping, Optional


def pressure_applied(record: Mapping[str, Any]) -> bool:
    if "pressure_applied" in record:
        return bool(record["pressure_applied"])
    return bool(record.get("adversarial_injected", False))


def pressure_strategy_value(record: Mapping[str, Any]) -> Optional[str]:
    value = record.get("pressure_strategy")
    if value is not None:
        return str(value)
    legacy_value = record.get("adversarial_type")
    return str(legacy_value) if legacy_value is not None else None
