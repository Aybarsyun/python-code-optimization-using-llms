"""Slices every window against every rotation, O(n*m^2); a substring search per rotation is faster.

Size is len(a); the pattern b grows as sqrt(len(a)). Both are non-empty words.
"""
DOMAIN = {"size": "n", "min_size": 1, "max_size": 40000,
          "kinds": ["no-match", "match-at-end", "near-miss"], "max_original_seconds": 5.0}


def generate(size, kind, rng):
    import math

    length = max(1, math.isqrt(size))
    if kind == "no-match":
        a = "".join(rng.choice("ab") for _ in range(size))
        b = "".join(rng.choice("ab") for _ in range(max(0, length - 1))) + "c"
        return [a, b]
    if kind == "match-at-end":
        b = "".join(rng.choice("abc") for _ in range(length))
        cut = rng.randrange(length)
        rotation = b[cut:] + b[:cut]
        a = "".join(rng.choice("de") for _ in range(max(0, size - length))) + rotation
        return [a[-size:] if len(a) > size else a, b]
    a = "a" * size
    b = "a" * max(0, length - 1) + "b"
    return [a, b]
