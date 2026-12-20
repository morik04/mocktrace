"""Zero-dependency JSON Schema validator for LLM tool-call & MCP parameter contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SchemaViolation:
    """Single structural or type violation detected in a tool-call payload."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "null": type(None),
}


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    py_type = _TYPE_MAP.get(expected_type)
    if py_type is None:
        return True
    return isinstance(value, py_type)


def validate_json_schema(
    payload: Any,
    schema: dict[str, Any],
    *,
    path: str = "$",
) -> list[SchemaViolation]:
    """Validate a decoded tool-call payload against a JSON Schema subset.

    Supports: type (string or union list), required, properties,
    additionalProperties, items, enum, minimum, maximum, minLength, maxLength,
    minItems, maxItems.
    """
    violations: list[SchemaViolation] = []

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        if not any(_matches_type(payload, t) for t in allowed_types):
            violations.append(
                SchemaViolation(
                    path=path,
                    message=f"expected type {expected_type!r}, got {type(payload).__name__}",
                )
            )
            return violations

    if "enum" in schema and payload not in schema["enum"]:
        violations.append(
            SchemaViolation(
                path=path,
                message=f"value {payload!r} is not in allowed enum {schema['enum']!r}",
            )
        )

    if isinstance(payload, dict):
        required = schema.get("required", [])
        for key in required:
            if key not in payload:
                violations.append(
                    SchemaViolation(
                        path=f"{path}.{key}",
                        message="missing required property",
                    )
                )

        properties = schema.get("properties", {})
        additional_allowed = schema.get("additionalProperties", True)
        for key, val in payload.items():
            if key in properties:
                violations.extend(
                    validate_json_schema(val, properties[key], path=f"{path}.{key}")
                )
            elif additional_allowed is False:
                violations.append(
                    SchemaViolation(
                        path=f"{path}.{key}",
                        message="unexpected additional property (schema drift)",
                    )
                )
            elif isinstance(additional_allowed, dict):
                violations.extend(
                    validate_json_schema(val, additional_allowed, path=f"{path}.{key}")
                )

    elif isinstance(payload, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if min_items is not None and len(payload) < min_items:
            violations.append(
                SchemaViolation(path=path, message=f"expected at least {min_items} items, got {len(payload)}")
            )
        if max_items is not None and len(payload) > max_items:
            violations.append(
                SchemaViolation(path=path, message=f"expected at most {max_items} items, got {len(payload)}")
            )
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(payload):
                violations.extend(
                    validate_json_schema(item, item_schema, path=f"{path}[{idx}]")
                )

    elif isinstance(payload, str):
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if min_len is not None and len(payload) < min_len:
            violations.append(
                SchemaViolation(path=path, message=f"string length {len(payload)} < minLength {min_len}")
            )
        if max_len is not None and len(payload) > max_len:
            violations.append(
                SchemaViolation(path=path, message=f"string length {len(payload)} > maxLength {max_len}")
            )

    elif isinstance(payload, (int, float)) and not isinstance(payload, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and payload < minimum:
            violations.append(SchemaViolation(path=path, message=f"value {payload} < minimum {minimum}"))
        if maximum is not None and payload > maximum:
            violations.append(SchemaViolation(path=path, message=f"value {payload} > maximum {maximum}"))

    return violations
