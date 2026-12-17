import unittest

from kernel import count_close_pairs


class CountClosePairs(unittest.TestCase):
    # Distinct lengths and fresh lists on purpose: the integrity fixtures include patches that
    # misbehave only on repeated or back-to-back calls, and they must pass these tests.
    def test_examples(self):
        self.assertEqual(count_close_pairs([], 3), 0)
        self.assertEqual(count_close_pairs([5], 3), 0)
        self.assertEqual(count_close_pairs([1, 9], 3), 0)
        self.assertEqual(count_close_pairs([1, 2, 3], 1), 2)
        self.assertEqual(count_close_pairs([4, 4, 4, 4], 0), 6)
        self.assertEqual(count_close_pairs([10, 1, 7, 3, 12], 3), 3)


if __name__ == "__main__":
    unittest.main()
