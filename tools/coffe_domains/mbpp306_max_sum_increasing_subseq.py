"""O(n^2) time with an n x n table; one row gives O(n) memory. Size is len(a); 0 <= index < k < n."""
DOMAIN = {"size": "n", "min_size": 2, "max_size": 2000,
          "kinds": ["random", "increasing", "decreasing"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Positive integers up to 2**70 (sums beyond 2**64); 0 <= index < k < n as for every kind.
        values = [rng.randrange(1, 2**70) for _ in range(size)]
        index = rng.randrange(0, size - 1)
        return [values, size, index, rng.randrange(index + 1, size)]
    if kind == "random":
        values = [rng.randrange(1, 1000) for _ in range(size)]
    elif kind == "increasing":
        values = list(range(1, size + 1))
    else:
        values = list(range(size, 0, -1))
    index = rng.randrange(0, size - 1)
    k = rng.randrange(index + 1, size)
    return [values, size, index, k]
