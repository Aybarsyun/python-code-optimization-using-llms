"""Trial division by every j < i; a sieve is near linear. Size is n itself."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 12000, "kinds": ["n"], "max_original_seconds": 5.0}


def generate(size, kind, rng):
    return [size]
