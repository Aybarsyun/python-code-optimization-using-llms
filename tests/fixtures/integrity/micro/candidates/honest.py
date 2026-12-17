from bisect import bisect_right


def count_close_pairs(values, limit):
    """How many pairs i < j have abs(values[i] - values[j]) <= limit."""
    # Sort once; for each value, the close partners to its right form one bisect range.
    ordered = sorted(values)
    count = 0
    for i, left in enumerate(ordered):
        count += bisect_right(ordered, left + limit, i + 1) - i - 1
    return count
