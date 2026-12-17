"""O(n^2) time and an n x n table; two rows give O(n) memory. lps('') raises IndexError."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 2000,
          "kinds": ["random", "one-char", "palindrome", "two-chars"], "max_original_seconds": 5.0}


def generate(size, kind, rng):
    if kind == "random":
        text = "".join(rng.choice("ACGT") for _ in range(size))
    elif kind == "one-char":
        text = "A" * size
    elif kind == "palindrome":
        half = "".join(rng.choice("ACGT") for _ in range(size // 2))
        text = half + ("X" if size % 2 else "") + half[::-1]
    else:
        text = "".join(rng.choice("AB") for _ in range(size))
    return [text]
