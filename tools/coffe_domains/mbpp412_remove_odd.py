"""Removes while iterating, O(n^2), and skips the element after each removal; remove() deletes the
first equal value, not the current one. A rewrite must reproduce both quirks and the mutation."""
# The entry point mutates its list argument: timing copies arguments before each call.
MUTATES_ARGUMENTS = True
DOMAIN = {"size": "n", "min_size": 0, "max_size": 40000,
          "kinds": ["all-odd", "random", "alternating", "duplicates"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"], "oracle_kinds": ["wide"]}


def generate(size, kind, rng):
    if kind == "wide":
        # Integers near 2**70 of both parities, about two copies of each (remove() deletes the
        # first equal value).
        pool = [rng.randrange(-2**70, 2**70) for _ in range(max(1, size // 2))]
        return [[rng.choice(pool) for _ in range(size)]]
    if kind == "all-odd":
        return [[2 * rng.randrange(-10**5, 10**5) + 1 for _ in range(size)]]
    if kind == "random":
        return [[rng.randrange(-10**5, 10**5) for _ in range(size)]]
    if kind == "alternating":
        return [[index if index % 2 == 0 else -index for index in range(size)]]
    return [[rng.choice([1, 2, 3, 3, 5]) for _ in range(size)]]
