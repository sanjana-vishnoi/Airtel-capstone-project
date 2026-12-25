import json

def _rule(spec, default):
    if "allowed" in spec:
        return "one of " + ", ".join(spec["allowed"])
    return default

CONTRACT = {
    "reasoning": {"type": "str", "rule": "string (one sentence)"},
    "customer_name": {"type": "str_or_null", "rule": "string or null"},
    "product": {"type": "str_or_null", "rule": "string or null"},
    "issue_type": {
        "type": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "enum",
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "bool", "rule": "boolean"},
    "amount_inr": {
        "type": "number_or_null",
        "rule": "number or null (a boolean is not a number)",
    },
}

for _spec in CONTRACT.values():
    _spec.setdefault("rule", _rule(_spec, ""))

def clean_for_prompt(text: str) -> str:
    return " ".join(text.replace("!", "").split())

def build_prompt(text: str, feedback: str = "") -> str:
    contract_spec = {k: v["rule"] for k, v in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract:",
        json.dumps(contract_spec),
    ]
    if feedback:
        lines.append(feedback.strip())
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)

def parse(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ValueError("Response must be a string")
    if raw.startswith("```") or not raw.startswith("{"):
        raise ValueError("Response is not a raw JSON object")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj

def check(result: dict) -> list:
    problems = list()
    if not isinstance(result, dict):
        return ["result is not a JSON object"]

    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue
        val = result[key]
        kind = spec["type"]

        if kind == "str":
            if not isinstance(val, str):
                problems.append(f"{key} must be a string")
        elif kind == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"{key} must be string or null")
        elif kind == "enum":
            if not isinstance(val, str) or val not in spec["allowed"]:
                problems.append(f"{key} must be one of {spec['allowed']}")
        elif kind == "bool":
            if not isinstance(val, bool):
                problems.append(f"{key} must be boolean")
        elif kind == "number_or_null":
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                problems.append(f"{key} must be number or null (not boolean)")

    return problems

