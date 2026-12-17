"""Runs a pure-Python sieve up to max(A) and, for every prime, scans the multiples of its powers to
find the largest power dividing some A_i: O(max(A) log max(A)) interpreted steps however few
numbers are given, where factoring only the given numbers with a smallest-factor sieve (or
gcd-based LCM modulo the prime) does much less work. Input is N and one line of N integers;
the output is one residue modulo 10^9+7. Worst case: values near 10^6."""
SOURCE = {
    "dataset": "codeparrot/apps", "index": 105,
    "prompt_sha256": "99516054455a4d60a79107a74479b3ac02b28eee55ff3a77c7ed3280c37629b3",
    "solution": 62, "upstream": "AtCoder ABC 152 E, Flatten",
}
DOMAIN = {"size": "n", "min_size": 1, "max_size": 10000,
          "kinds": ["large", "random", "primes", "small"], "max_original_seconds": 5.0}
DECLARED = {
    "search": [[2000, "large", 101], [10000, "large", 102], [10000, "primes", 103]],
    "validation": [[6000, "large", 201], [8000, "random", 202]],
}
MAX_TESTS = 50


def validate(text):
    if not text.endswith("\n"):
        raise ValueError("input must end with a newline")
    lines = text[:-1].split("\n")
    n = int(lines[0])
    if len(lines) != 2 or lines[0] != str(n) or not 1 <= n <= 10000:
        raise ValueError("expected 'N' with 1 <= N <= 10^4 and one line of N integers")
    values = lines[1].split(" ")
    if len(values) != n:
        raise ValueError("expected exactly N integers on the second line")
    for item in values:
        value = int(item)
        if item != str(value) or not 1 <= value <= 10**6:
            raise ValueError("A_i must be an integer in [1, 10^6]")


def _primes_between(low, high):
    flags = bytearray([1]) * (high + 1)
    flags[0:2] = b"\x00\x00"
    for value in range(2, int(high**0.5) + 1):
        if flags[value]:
            flags[value * value::value] = bytearray(len(range(value * value, high + 1, value)))
    return [value for value in range(max(2, low), high + 1) if flags[value]]


def generate(size, kind, rng):
    if kind == "large":
        values = [rng.randint(900000, 10**6) for _ in range(size)]
    elif kind == "random":
        values = [rng.randint(1, 10**6) for _ in range(size)]
    elif kind == "primes":
        pool = _primes_between(500000, 10**6)
        values = [rng.choice(pool) for _ in range(size)]
    else:
        values = [rng.randint(1, 1000) for _ in range(size)]
    return f"{size}\n" + " ".join(str(value) for value in values) + "\n"
