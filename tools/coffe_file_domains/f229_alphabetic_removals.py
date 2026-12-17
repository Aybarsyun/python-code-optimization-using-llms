"""Copies the string one character at a time with module-level `t += ch` and builds the answer the
same way; at module level CPython 3.12+ cannot extend the string in place, so both loops copy
O(n^2) characters, where slicing or one join is O(n). Input is 'n k' and a long string; the
output is one string. When every letter is removed the original prints an empty line; the
statement allows printing nothing instead, but the harness compares bytes, so that rewrite is
a (labelled) whitespace-only difference."""
SOURCE = {
    "dataset": "codeparrot/apps", "index": 229,
    "prompt_sha256": "31b2f8199451aec4dd863e61c0eb642197863c3ce9d474b24391e2b6562c128f",
    "solution": 3, "upstream": "Codeforces 999 C, Alphabetic Removals",
}
DOMAIN = {"size": "n", "min_size": 1, "max_size": 400000,
          "kinds": ["random", "few-letters", "remove-all", "sorted"], "max_original_seconds": 5.0}
DECLARED = {
    "search": [[150000, "random", 101], [300000, "random", 102], [300000, "few-letters", 103]],
    "validation": [[400000, "random", 201], [350000, "few-letters", 202]],
}
MAX_TESTS = 50


def validate(text):
    if not text.endswith("\n"):
        raise ValueError("input must end with a newline")
    lines = text[:-1].split("\n")
    if len(lines) != 2:
        raise ValueError("expected two lines")
    n, k = (int(item) for item in lines[0].split(" "))
    if lines[0] != f"{n} {k}" or not 1 <= k <= n <= 400000:
        raise ValueError("need 1 <= k <= n <= 4*10^5")
    if len(lines[1]) != n or any(char not in "abcdefghijklmnopqrstuvwxyz" for char in lines[1]):
        raise ValueError("s must be n lowercase Latin letters")


def generate(size, kind, rng):
    if kind == "few-letters":
        text = "".join(rng.choice("xyz") for _ in range(size))
        k = rng.randint(1, size)
    elif kind == "remove-all":
        text = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(size))
        k = size
    elif kind == "sorted":
        text = "".join(sorted(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(size)))
        k = rng.randint(1, size)
    else:
        text = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(size))
        k = rng.randint(1, size)
    return f"{size} {k}\n{text}\n"
