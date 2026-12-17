"""Answers the queries offline in O(q), but builds the output with module-level `st += str(x) + " "`,
which CPython 3.12+ cannot extend in place: O(q^2) character copies, where one join is O(q).
Input is q query lines of two shapes ('1 x' and '2 x y'). The original prints a trailing space
before the newline (as COFFE's expected outputs do): a rewrite with ' '.join drops it, which is
a whitespace-only difference the harness rejects and labels."""
SOURCE = {
    "dataset": "deepmind/code_contests", "index": 54,
    "prompt_sha256": "99f3b03fbfe643681e85ec60b26c0fb3f0e5db2f0ee4dfebbea197682770ad50",
    "solution": 37, "upstream": "Codeforces 1620 E, Replace the Numbers",
}
DOMAIN = {"size": "n", "min_size": 1, "max_size": 100000,
          "kinds": ["append-heavy", "replace-heavy", "chains", "large-values"], "max_original_seconds": 5.0}
DECLARED = {
    "search": [[40000, "append-heavy", 101], [80000, "append-heavy", 102], [80000, "chains", 103]],
    "validation": [[100000, "append-heavy", 201], [90000, "large-values", 202]],
}
MAX_TESTS = 50


def validate(text):
    if not text.endswith("\n"):
        raise ValueError("input must end with a newline")
    lines = text[:-1].split("\n")
    q = int(lines[0])
    if lines[0] != str(q) or not 1 <= q <= 500000 or len(lines) != q + 1:
        raise ValueError("expected q in [1, 5*10^5] and q query lines")
    appends = 0
    for line in lines[1:]:
        parts = line.split(" ")
        values = [int(item) for item in parts]
        if " ".join(str(value) for value in values) != line:
            raise ValueError("queries are integers separated by single spaces")
        if values[0] == 1 and len(values) == 2:
            appends += 1
        elif not (values[0] == 2 and len(values) == 3):
            raise ValueError("a query is '1 x' or '2 x y'")
        if not all(1 <= value <= 500000 for value in values[1:]):
            raise ValueError("x and y must be in [1, 5*10^5]")
    if appends == 0:
        raise ValueError("at least one query of the first type is required")


def generate(size, kind, rng):
    top = 500000 if kind == "large-values" else max(2, min(500000, size // 10 + 2))
    appends = {"append-heavy": 0.8, "replace-heavy": 0.3, "chains": 0.5, "large-values": 0.6}[kind]
    queries = [f"1 {rng.randint(1, top)}"]
    chain = rng.randint(1, top)
    for _ in range(size - 1):
        if rng.random() < appends:
            queries.append(f"1 {rng.randint(1, top)}")
        elif kind == "chains":
            following = rng.randint(1, top)
            queries.append(f"2 {chain} {following}")
            chain = following
        else:
            queries.append(f"2 {rng.randint(1, top)} {rng.randint(1, top)}")
    rng.shuffle(queries)
    return f"{size}\n" + "".join(f"{query}\n" for query in queries)
