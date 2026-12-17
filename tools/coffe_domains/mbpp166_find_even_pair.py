"""O(n^2) pair scan; the count follows from the numbers of even and odd values in O(n)."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 5000,
          "kinds": ["random", "all-even", "all-odd", "negative"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Integers near 2**70 of both parities and signs.
        return [[rng.randrange(-2**70, 2**70) for _ in range(size)]]
    if kind == "random":
        return [[rng.randrange(-10**6, 10**6) for _ in range(size)]]
    if kind == "all-even":
        return [[2 * rng.randrange(10**6) for _ in range(size)]]
    if kind == "all-odd":
        return [[2 * rng.randrange(10**6) + 1 for _ in range(size)]]
    return [[-rng.randrange(1, 10**6) for _ in range(size)]]
