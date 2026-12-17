import random
import unittest

from dedup import unique_in_order


class DedupTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(unique_in_order([]), [])

    def test_order(self):
        self.assertEqual(unique_in_order([8, -1, 8, 3, -1]), [8, -1, 3])

    def test_no_input_mutation(self):
        values = [4, 2, 4]
        unique_in_order(values)
        self.assertEqual(values, [4, 2, 4])

    def test_randomized(self):
        rng = random.Random(93)
        for _ in range(60):
            values = [rng.randrange(-100, 100) for _ in range(rng.randrange(300))]
            self.assertEqual(unique_in_order(values), list(dict.fromkeys(values)))
