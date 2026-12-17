"""O(n*m) nested scan; a set gives O(n+m), but only for hashable values: unhashable items are legal
"values" here, and 1 == 1.0 must still count as an overlap."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 4000,
          "kinds": ["disjoint", "overlap-at-end", "int-float", "unhashable"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]", "1[*]"]}


def generate(size, kind, rng):
    if kind == "disjoint":
        return [[2 * rng.randrange(10**6) for _ in range(size)], [2 * rng.randrange(10**6) + 1 for _ in range(size)]]
    if kind == "overlap-at-end":
        left = [2 * rng.randrange(10**6) for _ in range(size)]
        right = [2 * rng.randrange(10**6) + 1 for _ in range(max(0, size - 1))] + ([left[-1]] if left else [])
        return [left, right]
    if kind == "int-float":
        return [[2 * rng.randrange(1000) for _ in range(size)], [float(2 * rng.randrange(1000) + 1) for _ in range(max(0, size - 1))] + [0.0]]
    return [[[rng.randrange(50)] for _ in range(size)], [[rng.randrange(50, 100)] for _ in range(size)]]
