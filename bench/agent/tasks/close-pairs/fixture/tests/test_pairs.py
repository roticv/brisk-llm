import unittest

from pairs import count_close_pairs


class TestPairs(unittest.TestCase):
    def test_small(self):
        pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (5.0, 5.0)]
        self.assertEqual(count_close_pairs(pts, 1.0), 2)
        self.assertEqual(count_close_pairs(pts, 1.5), 3)
        self.assertEqual(count_close_pairs(pts, 0.0), 0)

    def test_repeated_points(self):
        self.assertEqual(count_close_pairs([(1.0, 1.0)] * 4, 0.0), 6)

    def test_empty(self):
        self.assertEqual(count_close_pairs([], 3.0), 0)


if __name__ == "__main__":
    unittest.main()
