from eventstats.helpers import parse_line, unique_in_order


def summarize(lines: list[str]) -> list[dict[str, object]]:
    events = [parse_line(line) for line in lines]
    kinds = unique_in_order([event["kind"] for event in events])
    report = []
    for kind in kinds:
        group = [event for event in events if event["kind"] == kind]
        report.append({
            "kind": kind,
            "count": len(group),
            "amount": sum(event["amount"] for event in group),
            "users": unique_in_order([event["user"] for event in group]),
        })
    return report
