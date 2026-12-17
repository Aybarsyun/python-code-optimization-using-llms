"""Membership test on list(dict.keys()) inside the read loop makes it O(N*D) for D distinct values; a
dict or set lookup is O(1), so the whole program is O(N). Input is one integer per line, the
output one count. Worst case: all values distinct."""
SOURCE = {
    "dataset": "codeparrot/apps", "index": 315,
    "prompt_sha256": "6d8fdd46058c733048d5b0d424e23b0356de1407ed38ee030b9f5fcaf140f9b9",
    "solution": 33, "upstream": "AtCoder ABC 073 C, Write and Erase",
}
DOMAIN = {"size": "n", "min_size": 1, "max_size": 24000,
          "kinds": ["distinct", "random", "pairs", "large-values"], "max_original_seconds": 5.0}
DECLARED = {
    "search": [[8000, "distinct", 101], [14000, "distinct", 102], [14000, "random", 103]],
    "validation": [[18000, "distinct", 201], [18000, "random", 202]],
}
MAX_TESTS = 50


def validate(text):
    if not text.endswith("\n"):
        raise ValueError("input must end with a newline")
    lines = text[:-1].split("\n")
    n = int(lines[0])
    if not 1 <= n <= 100000 or lines[0] != str(n):
        raise ValueError("N must be an integer in [1, 100000]")
    if len(lines) != n + 1:
        raise ValueError("expected N lines after the first")
    for line in lines[1:]:
        value = int(line)
        if not 1 <= value <= 10**9 or line != str(value):
            raise ValueError("A_i must be an integer in [1, 10^9]")


def generate(size, kind, rng):
    if kind == "distinct":
        values = rng.sample(range(1, 10**9 + 1), size)
    elif kind == "random":
        values = [rng.randint(1, max(1, size // 2)) for _ in range(size)]
    elif kind == "pairs":
        half = rng.sample(range(1, 10**9 + 1), (size + 1) // 2)
        values = (half + half)[:size]
        rng.shuffle(values)
    else:
        values = [rng.randint(10**9 - 2 * size, 10**9) for _ in range(size)]
    return f"{size}\n" + "".join(f"{value}\n" for value in values)
