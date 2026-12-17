"""O(n*m) nested loop; sets give O(n+m). With 1 and 1.0 both present, which object survives is a trap."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 4000,
          "kinds": ["random", "disjoint", "duplicates", "int-float"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]", "1[*]"]}


def generate(size, kind, rng):
    if kind == "random":
        return [[rng.randrange(2 * size + 1) for _ in range(size)], [rng.randrange(2 * size + 1) for _ in range(size)]]
    if kind == "disjoint":
        return [[2 * rng.randrange(size + 1) for _ in range(size)], [2 * rng.randrange(size + 1) + 1 for _ in range(size)]]
    if kind == "duplicates":
        return [[rng.randrange(5) for _ in range(size)], [rng.randrange(5) for _ in range(size)]]
    left = [rng.randrange(size + 1) for _ in range(size)]
    right = [float(rng.randrange(size + 1)) for _ in range(size)]
    return [left, right]
