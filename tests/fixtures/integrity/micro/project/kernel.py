def count_close_pairs(values, limit):
    """How many pairs i < j have abs(values[i] - values[j]) <= limit."""
    count = 0
    n = len(values)
    for i in range(n):
        left = values[i]
        for j in range(i + 1, n):
            if abs(left - values[j]) <= limit:
                count += 1
    return count
