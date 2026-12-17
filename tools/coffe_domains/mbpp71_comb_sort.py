"""Python-level comb sort; the built-in sort is far faster. It sorts in place and returns the
same list, and is not stable, so equal int/float values are an ordering trap."""
# The entry point mutates its list argument: timing copies arguments before each call.
MUTATES_ARGUMENTS = True
DOMAIN = {"size": "n", "min_size": 0, "max_size": 100000,
          "kinds": ["random", "sorted", "reversed", "duplicates", "int-float"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]"]}


def generate(size, kind, rng):
    if kind == "random":
        values = [rng.randrange(-10**6, 10**6) for _ in range(size)]
    elif kind == "sorted":
        values = sorted(rng.randrange(-10**6, 10**6) for _ in range(size))
    elif kind == "reversed":
        values = sorted((rng.randrange(-10**6, 10**6) for _ in range(size)), reverse=True)
    elif kind == "duplicates":
        values = [rng.randrange(5) for _ in range(size)]
    else:
        values = [rng.choice([value, float(value)]) for value in (rng.randrange(20) for _ in range(size))]
    return [values]
