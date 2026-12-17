"""O(n^2) pair scan; tracking the two largest and two smallest values is O(n). Which pair is
returned on equal products, and in which order, is a trap. Fewer than two values return a string."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 3500,
          "kinds": ["random", "positive", "negative", "ties"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Integers near 2**70 of both signs: products near 2**140.
        return [[rng.choice((-1, 1)) * rng.randrange(2**69, 2**70) for _ in range(size)]]
    if kind == "random":
        return [[rng.randrange(-1000, 1001) for _ in range(size)]]
    if kind == "positive":
        return [[rng.randrange(1, 10**6) for _ in range(size)]]
    if kind == "negative":
        return [[-rng.randrange(1, 10**6) for _ in range(size)]]
    return [[rng.choice([-3, -2, 2, 3, 6, 1]) for _ in range(size)]]
