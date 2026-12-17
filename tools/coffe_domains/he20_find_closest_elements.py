"""O(n^2) pair scan; sorting gives O(n log n). Equal gaps make the first-found pair a behavior trap."""
DOMAIN = {"size": "n", "min_size": 2, "max_size": 2500,
          "kinds": ["random", "ties", "duplicates", "negative"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"]}


def generate(size, kind, rng):
    if kind == "random":
        values = [rng.uniform(-1000.0, 1000.0) for _ in range(size)]
    elif kind == "ties":
        values = [float(index) for index in range(size)]  # every adjacent gap is 1.0
        rng.shuffle(values)
    elif kind == "duplicates":
        values = [float(rng.randrange(max(2, size // 3))) for _ in range(size)]
    else:
        values = [-rng.uniform(0.0, 1000.0) for _ in range(size)]
    return [values]
