def unique_sorted(words):
    """The distinct words in sorted order: independent of hash order."""
    return sorted(set(words))


def longest(words):
    """A longest word. Ties are broken by set iteration order, which depends on PYTHONHASHSEED."""
    return max(set(words), key=len)
