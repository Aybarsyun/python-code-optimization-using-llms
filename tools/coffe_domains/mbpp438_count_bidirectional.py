"""O(n^2) pair scan. Its test repeats one condition, so it counts later pairs whose first value
equals an earlier pair's second value: a rewrite must keep that, not true bidirectionality."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 4000,
          "kinds": ["random", "symmetric", "self-pairs", "duplicates"], "max_original_seconds": 5.0,
          "element_paths": ["0[*][*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Pairs of integers near 2**70 from about sqrt(n) values, so matching pairs occur.
        pool = [rng.randrange(-2**70, 2**70) for _ in range(int(size ** 0.5) + 1)]
        return [[[rng.choice(pool), rng.choice(pool)] for _ in range(size)]]
    if kind == "random":
        return [[[rng.randrange(size + 1), rng.randrange(size + 1)] for _ in range(size)]]
    if kind == "symmetric":
        pairs = []
        while len(pairs) < size:
            first, second = rng.randrange(size + 1), rng.randrange(size + 1)
            pairs += [[first, second], [second, first]]
        return [pairs[:size]]
    if kind == "self-pairs":
        return [[[value, value] for value in (rng.randrange(10) for _ in range(size))]]
    return [[[rng.randrange(3), rng.randrange(3)] for _ in range(size)]]
