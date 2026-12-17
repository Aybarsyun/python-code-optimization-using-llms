"""An outer loop repeats an O(n) count n times, O(n^2); O(sqrt n) suffices. divisor(0) raises
UnboundLocalError in the original, which a rewrite must keep."""
DOMAIN = {"size": "n", "min_size": 0, "max_size": 6000,
          "kinds": ["n", "prime", "highly-composite"], "max_original_seconds": 5.0}


def generate(size, kind, rng):
    def is_prime(value):
        return value > 1 and all(value % factor for factor in range(2, int(value ** 0.5) + 1))

    if kind == "n":
        return [size]
    if kind == "prime":
        value = size
        while value > 1 and not is_prime(value):
            value -= 1
        return [value]
    best, best_count = size, -1
    for value in range(max(1, size - 60), size + 1):
        count = sum(1 for factor in range(1, int(value ** 0.5) + 1) if value % factor == 0)
        if count > best_count:
            best, best_count = value, count
    return [best]
