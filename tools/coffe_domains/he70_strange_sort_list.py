"""O(n^2) repeated min/max/remove; one sort gives O(n log n). The original empties its input list."""
# The entry point mutates its list argument: timing copies arguments before each call.
MUTATES_ARGUMENTS = True
DOMAIN = {"size": "n", "min_size": 0, "max_size": 15000,
          "kinds": ["random", "duplicates", "sorted", "negative"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Integers near 2**70, about two copies of each.
        pool = [rng.randrange(-2**70, 2**70) for _ in range(max(1, size // 2))]
        return [[rng.choice(pool) for _ in range(size)]]
    if kind == "random":
        values = [rng.randrange(-size, size + 1) for _ in range(size)]
    elif kind == "duplicates":
        values = [rng.randrange(4) for _ in range(size)]
    elif kind == "sorted":
        values = sorted(rng.randrange(-size, size + 1) for _ in range(size))
    else:
        values = [-rng.randrange(1, size + 2) for _ in range(size)]
    return [values]
