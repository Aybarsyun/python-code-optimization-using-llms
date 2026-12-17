"""O(n^2) pair scan; sorting finds the closest gap in O(n log n). Worst case: no close pair."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 3000,
          "kinds": ["spread", "random", "duplicates", "negative"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"]}


def generate(size, kind, rng):
    threshold = 0.5
    if kind == "spread":
        values = [float(index) for index in range(size)]  # gaps of 1.0 >= threshold: full scan
    elif kind == "random":
        values = [rng.uniform(-size, size) for _ in range(size)]
    elif kind == "duplicates":
        values = [float(rng.randrange(max(1, size // 4))) * 2.0 for _ in range(size)]
    else:
        values = [-float(index) * 1.5 for index in range(size)]
    rng.shuffle(values)
    return [values, threshold]
