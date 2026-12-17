"""Builds the Fibonacci numbers up to 100,001 as exact big integers before reading the input, and
multiplies them exactly, reducing modulo 10^9+7 only at the end: quadratic big-integer work and
hundreds of MB of memory where a modular DP over N steps is linear. Input is a header line and
one broken step per line. Worst case: no broken steps, so the exact product is largest."""
SOURCE = {
    "dataset": "codeparrot/apps", "index": 153,
    "prompt_sha256": "b9f10c722fa2a108d9566acb4d6e46847cfbe427a07262a689d903de465b4109",
    "solution": 85, "upstream": "AtCoder ABC 129 C, Typical Stairs",
}
DOMAIN = {"size": "n", "min_size": 1, "max_size": 100000,
          "kinds": ["sparse", "dense", "random", "blocked"], "max_original_seconds": 5.0}
DECLARED = {
    "search": [[40000, "sparse", 101], [100000, "sparse", 102], [100000, "dense", 103]],
    "validation": [[90000, "sparse", 201], [90000, "random", 202]],
}
MAX_TESTS = 50


def validate(text):
    if not text.endswith("\n"):
        raise ValueError("input must end with a newline")
    lines = text[:-1].split("\n")
    header = lines[0].split(" ")
    if len(header) != 2:
        raise ValueError("the first line must be 'N M'")
    n, m = int(header[0]), int(header[1])
    if lines[0] != f"{n} {m}":
        raise ValueError("the first line must be 'N M'")
    if not 1 <= n <= 100000 or not 0 <= m <= n - 1:
        raise ValueError("need 1 <= N <= 10^5 and 0 <= M <= N-1")
    if len(lines) != m + 1:
        raise ValueError("expected M lines after the first")
    previous = 0
    for line in lines[1:]:
        value = int(line)
        if line != str(value) or not previous < value <= n - 1:
            raise ValueError("a_i must be strictly increasing integers in [1, N-1]")
        previous = value


def generate(size, kind, rng):
    steps = range(1, size)
    if kind == "sparse":
        broken = sorted(rng.sample(steps, min(len(steps), rng.randint(0, 3))))
    elif kind == "dense":
        broken = []
        step = rng.randint(1, 3)
        while step < size:
            broken.append(step)
            step += rng.choice((2, 3))
    elif kind == "random":
        broken = sorted(step for step in steps if rng.random() < 0.05)
        broken = [step for index, step in enumerate(broken) if index == 0 or broken[index - 1] != step - 1]
    else:
        broken = sorted(rng.sample(steps, min(len(steps), rng.randint(0, 6))))
        if size >= 3:
            first = rng.randint(1, size - 2)
            broken = sorted(set(broken) | {first, first + 1})
    return f"{size} {len(broken)}\n" + "".join(f"{step}\n" for step in broken)
