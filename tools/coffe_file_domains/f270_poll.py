"""Counts votes with a membership test on list(dict.keys()) per vote, O(N*D) for D distinct strings; a
dict is O(N). Input is one string per line; the output is every most frequent string in
lexicographic order, one per line, so a tie of all distinct strings prints N lines."""
SOURCE = {
    "dataset": "codeparrot/apps", "index": 270,
    "prompt_sha256": "a7228eccd35982287c64820a5b1c708a51223dde93953aec63adc685cce6ef45",
    "solution": 13, "upstream": "AtCoder ABC 155 C, Poll",
}
DOMAIN = {"size": "n", "min_size": 1, "max_size": 20000,
          "kinds": ["distinct", "ties", "one-winner", "short"], "max_original_seconds": 5.0}
DECLARED = {
    "search": [[6000, "distinct", 101], [12000, "distinct", 102], [12000, "ties", 103]],
    "validation": [[16000, "distinct", 201], [16000, "ties", 202]],
}
MAX_TESTS = 50


def validate(text):
    if not text.endswith("\n"):
        raise ValueError("input must end with a newline")
    lines = text[:-1].split("\n")
    n = int(lines[0])
    if not 1 <= n <= 200000 or lines[0] != str(n):
        raise ValueError("N must be an integer in [1, 200000]")
    if len(lines) != n + 1:
        raise ValueError("expected N strings after the first line")
    for line in lines[1:]:
        if not 1 <= len(line) <= 10 or any(char not in "abcdefghijklmnopqrstuvwxyz" for char in line):
            raise ValueError("S_i must be 1 to 10 lowercase English letters")


def _word(rng, low, high):
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(low, high)))


def _distinct_words(rng, count, low, high):
    seen = set()
    words = []
    while len(words) < count:
        word = _word(rng, low, high)
        if word not in seen:
            seen.add(word)
            words.append(word)
    return words


def generate(size, kind, rng):
    if kind == "distinct":
        votes = _distinct_words(rng, size, 6, 10)
    elif kind == "ties":
        pool = _distinct_words(rng, max(1, (size + 2) // 3), 1, 10)
        votes = (pool * 3)[:size]
    elif kind == "one-winner":
        pool = _distinct_words(rng, max(1, size // 2), 1, 10)
        votes = [rng.choice(pool) for _ in range(size - size // 4)] + [pool[0]] * (size // 4)
    else:
        votes = [_word(rng, 1, 2) for _ in range(size)]
    rng.shuffle(votes)
    return f"{size}\n" + "".join(f"{vote}\n" for vote in votes)
