"""O(n*m) rescans on every partial match. A partial match running off the end raises IndexError
in the original; an optimized version must raise it too."""
DOMAIN = {"size": "n", "min_size": 1, "max_size": 40000,
          "kinds": ["worst", "present-at-end", "random", "partial-at-end"], "max_original_seconds": 5.0,
          "element_paths": ["0[*]", "1[*]"]}


def generate(size, kind, rng):
    import math

    length = max(2, math.isqrt(size))
    if kind == "worst":
        # Every 1 starts a partial match; the trailing 0s end each one before the list does.
        return [[1] * max(0, size - length) + [0] * min(size, length), [1] * (length - 1) + [2]]
    if kind == "present-at-end":
        pattern = [rng.randrange(3) for _ in range(length)]
        return [[rng.randrange(3) for _ in range(max(0, size - length))] + pattern, pattern]
    if kind == "random":
        return [[rng.randrange(4) for _ in range(size)], [rng.randrange(4) for _ in range(length)]]
    # The list ends with a proper prefix of the pattern: the scan reads past the end.
    pattern = [7] * length
    return [[rng.randrange(3) for _ in range(max(0, size - 1))] + [7], pattern]
