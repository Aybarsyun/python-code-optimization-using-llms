"""Exponential three-way recursion; iteration is linear. Size is n itself."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 25, "kinds": ["n"], "max_original_seconds": 5.0,
          "reference": "memoize", "reference_max_size": 2000}


def generate(size, kind, rng):
    return [size]
