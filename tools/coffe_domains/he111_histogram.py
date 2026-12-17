"""list.count inside a loop is O(n^2); one counting pass is O(n). Ties must return every letter."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 12000,
          "kinds": ["random", "one-letter", "tied", "skewed"], "max_original_seconds": 5.0}


def generate(size, kind, rng):
    letters = "abcdefghijklmnopqrstuvwxyz"
    if kind == "random":
        tokens = [rng.choice(letters) for _ in range(size)]
    elif kind == "one-letter":
        tokens = ["q"] * size
    elif kind == "tied":
        tokens = [letters[index % 5] for index in range(size)]
        rng.shuffle(tokens)
    else:
        tokens = [letters[min(25, int(rng.expovariate(0.7)))] for _ in range(size)]
    return [" ".join(tokens)]
