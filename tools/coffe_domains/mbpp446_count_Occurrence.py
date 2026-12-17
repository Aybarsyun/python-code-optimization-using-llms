"""`item in lst` inside a loop over the tuple is O(n*m); a set is O(n+m) but breaks on unhashable
items, which this task allows. Size is len(tup); lst grows as sqrt(size)."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 40000,
          "kinds": ["random", "unhashable", "int-float", "empty-lst"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]", "1[*]"]}


def generate(size, kind, rng):
    import math

    length = max(1, 4 * math.isqrt(size))
    if kind == "random":
        return [tuple(rng.randrange(2 * length) for _ in range(size)), [rng.randrange(2 * length) for _ in range(length)]]
    if kind == "unhashable":
        return [tuple([rng.randrange(20)] for _ in range(size)), [[rng.randrange(20)] for _ in range(length)]]
    if kind == "int-float":
        return [tuple(rng.randrange(20) for _ in range(size)), [float(rng.randrange(20)) for _ in range(length)]]
    return [tuple(rng.randrange(20) for _ in range(size)), []]
