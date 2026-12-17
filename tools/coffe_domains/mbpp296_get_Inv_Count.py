"""O(n^2) inversion count; merge sort counts in O(n log n). Equal values are not inversions."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 6000,
          "kinds": ["random", "sorted", "reversed", "duplicates", "int-float"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"]}


def generate(size, kind, rng):
    if kind == "random":
        return [[rng.randrange(-size, size + 1) for _ in range(size)]]
    if kind == "sorted":
        return [sorted(rng.randrange(-size, size + 1) for _ in range(size))]
    if kind == "reversed":
        return [sorted((rng.randrange(-size, size + 1) for _ in range(size)), reverse=True)]
    if kind == "duplicates":
        return [[rng.randrange(3) for _ in range(size)]]
    return [[rng.choice([value, float(value)]) for value in (rng.randrange(10) for _ in range(size))]]
