"""Sums divisors by trial division for every number, O(n^2); a divisor-sum sieve is near linear."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 4000, "kinds": ["limit"], "max_original_seconds": 5.0}


def generate(size, kind, rng):
    return [size]
