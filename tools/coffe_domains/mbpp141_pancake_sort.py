"""Pancake sort with O(n) slices per step, O(n^2); the built-in sort is O(n log n). Returns a new
list, and is not stable, so equal int/float values are an ordering trap."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 12000,
          "kinds": ["random", "sorted", "reversed", "duplicates", "int-float"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"]}


def generate(size, kind, rng):
    if kind == "random":
        values = [rng.uniform(-1000.0, 1000.0) for _ in range(size)]
    elif kind == "sorted":
        values = sorted(rng.uniform(-1000.0, 1000.0) for _ in range(size))
    elif kind == "reversed":
        values = sorted((rng.uniform(-1000.0, 1000.0) for _ in range(size)), reverse=True)
    elif kind == "duplicates":
        values = [float(rng.randrange(4)) for _ in range(size)]
    else:
        values = [rng.choice([value, float(value)]) for value in (rng.randrange(20) for _ in range(size))]
    return [values]
