"""Exponential recursion over (n, m); a DP table is O(n*m). Size is n; m varies by kind."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 22,
          "kinds": ["middle", "random-m", "edge-m"], "max_original_seconds": 5.0,
          "reference": "memoize", "reference_max_size": 300}


def generate(size, kind, rng):
    if kind == "middle":
        return [size, size // 2]
    if kind == "random-m":
        return [size, rng.randrange(0, size + 1)]
    return [size, rng.choice([0, max(0, size - 1), size, size + 1])]
