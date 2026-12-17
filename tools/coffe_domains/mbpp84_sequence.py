"""Newman-Conway sequence by unmemoized recursion, exponential; a table is linear. Size is n."""
DOMAIN = {"size": "n", "min_size": 1, "max_size": 25, "kinds": ["n"], "max_original_seconds": 5.0,
          "reference": "memoize", "reference_max_size": 2000}


def generate(size, kind, rng):
    return [size]
