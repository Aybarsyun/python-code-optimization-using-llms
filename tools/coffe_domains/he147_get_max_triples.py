"""O(n^3) triple enumeration; counting residues mod 3 is O(n). Size is n itself."""
DOMAIN = {"size": "n", "min_size": 1, "max_size": 250, "kinds": ["n"], "max_original_seconds": 5.0}


def generate(size, kind, rng):
    return [size]
