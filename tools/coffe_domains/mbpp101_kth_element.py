"""An O(n^2) bubble-sort loop that compares with == and so never swaps; the answer is arr[k-1]."""
DOMAIN = {"size": "n", "min_size": 1, "max_size": 5000,
          "kinds": ["random", "k-first", "k-last", "duplicates"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Integers near 2**70, k legal (1 <= k <= n).
        return [[rng.randrange(-2**70, 2**70) for _ in range(size)], rng.randrange(1, size + 1)]
    values = [rng.randrange(-size, size + 1) for _ in range(size)]
    if kind == "duplicates":
        values = [rng.randrange(3) for _ in range(size)]
    k = {"k-first": 1, "k-last": size}.get(kind, rng.randrange(1, size + 1))
    return [values, k]
