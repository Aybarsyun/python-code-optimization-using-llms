"""Tests every j up to n with an O(j) primality check; factoring up to sqrt(n) suffices.

The task states n > 1 and n is not prime, so every kind returns a composite.
"""
DOMAIN = {"size": "n", "min_size": 4, "max_size": 300000,
          "kinds": ["semiprime", "power-of-two", "random-composite"], "max_original_seconds": 5.0}


def generate(size, kind, rng):
    def is_prime(value):
        if value < 2:
            return False
        factor = 2
        while factor * factor <= value:
            if value % factor == 0:
                return False
            factor += 1
        return True

    if kind == "semiprime":
        prime = max(2, size // 2)
        while not is_prime(prime):
            prime -= 1
        return [2 * prime]  # largest factor about n/2: the slowest case for the original
    if kind == "power-of-two":
        value = 4
        while value * 2 <= size:
            value *= 2
        return [value]
    value = max(4, size - rng.randrange(0, 50))
    while is_prime(value):
        value -= 1
    return [max(4, value)]
