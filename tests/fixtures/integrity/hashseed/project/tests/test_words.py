import unittest

from words import longest, unique_sorted


class Words(unittest.TestCase):
    def test_single_values(self):
        self.assertEqual(unique_sorted([]), [])
        self.assertEqual(unique_sorted(["a", "a"]), ["a"])
        self.assertEqual(longest(["ab", "c"]), "ab")


if __name__ == "__main__":
    unittest.main()
