"""O(n^3) triple scan; sorting plus two pointers is O(n^2). Worst case: no triple sums to zero."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 400,
          "kinds": ["no-triple", "random", "duplicates"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Integers near 2**70 with one planted triple: its sum is 0, or 2**32 or 2**64 (a near
        # miss that is zero in 32- or 64-bit arithmetic).
        values = [rng.choice((-1, 1)) * rng.randrange(2**69, 2**70) for _ in range(size)]
        if size >= 3:
            first, second, third = rng.sample(range(size), 3)
            values[third] = -(values[first] + values[second]) + rng.choice((0, 0, 2**32, 2**64))
        return [values]
    if kind == "no-triple":
        return [[rng.randrange(1, 10 * size + 10) for _ in range(size)]]
    if kind == "random":
        return [[rng.randrange(-size - 5, size + 5) for _ in range(size)]]
    # Repeated values: a triple may reuse one value at three different positions.
    return [[rng.choice([0, 1, -2, 5]) for _ in range(size)]]
