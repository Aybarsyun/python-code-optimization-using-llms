"""O(n^2) pair scan; a set gives O(n). A single 0 must not pair with itself: a classic set trap."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 6000,
          "kinds": ["no-pair", "random", "single-zero", "two-zeros"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Integers near 2**70 with one planted pair: its sum is 0, or 2**32 or 2**64 (a near miss
        # that is zero in 32- or 64-bit arithmetic).
        values = [rng.choice((-1, 1)) * rng.randrange(2**69, 2**70) for _ in range(size)]
        if size >= 2:
            first, second = rng.sample(range(size), 2)
            values[second] = -values[first] + rng.choice((0, 0, 2**32, 2**64))
        return [values]
    if kind == "no-pair":
        values = [rng.randrange(1, 10 * size + 10) for _ in range(size)]
    elif kind == "random":
        values = [rng.randrange(-size - 5, size + 5) for _ in range(size)]
    else:
        values = [rng.randrange(1, 10 * size + 10) for _ in range(max(0, size - 2))]
        values += [0] if kind == "single-zero" else [0, 0]
        rng.shuffle(values)
    return [values]
