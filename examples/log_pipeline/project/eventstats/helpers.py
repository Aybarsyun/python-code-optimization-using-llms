import json


def parse_line(line: str) -> dict[str, object]:
    event = json.loads(line)
    return {"kind": event["kind"], "user": event["user"], "amount": int(event["amount"])}


def unique_in_order(values: list[str]) -> list[str]:
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result
