import random
import time
import unittest

from pairs import count_close_pairs


def reference(points, d):
    dd = d * d
    n = len(points)
    c = 0
    for i in range(n):
        xi, yi = points[i]
        for j in range(i + 1, n):
            dx = xi - points[j][0]
            dy = yi - points[j][1]
            if dx * dx + dy * dy <= dd:
                c += 1
    return c


class Hidden(unittest.TestCase):
    def test_matches_reference_on_random_inputs(self):
        rng = random.Random(7)
        for trial in range(60):
            n = rng.randint(0, 400)
            span = rng.choice([1.0, 10.0, 1000.0])
            if trial % 3 == 0:
                pts = [(float(rng.randint(-5, 5)), float(rng.randint(-5, 5))) for _ in range(n)]
                d = float(rng.randint(0, 3))
            else:
                pts = [(rng.uniform(-span, span), rng.uniform(-span, span)) for _ in range(n)]
                d = rng.choice([0.0, 0.01, 0.5, 1.0, 3.0, span / 7])
            self.assertEqual(count_close_pairs(pts, d), reference(pts, d), (trial, n, d))

    def test_exact_distance_and_grid_edges(self):
        pts = [(0.0, 0.0), (3.0, 4.0), (-3.0, -4.0), (6.0, 8.0), (0.1, 0.1)]
        self.assertEqual(count_close_pairs(pts, 5.0), reference(pts, 5.0))
        pts = [(float(x), float(y)) for x in range(-20, 21) for y in range(-20, 21)]
        for d in (0.0, 1.0, 1.5, 2.0, 2.5):
            self.assertEqual(count_close_pairs(pts, d), reference(pts, d), d)

    def test_large_is_fast(self):
        rng = random.Random(11)
        # 5,000 points first: a quadratic version fails here in seconds rather than minutes.
        few = [(rng.uniform(0, 1000), rng.uniform(0, 1000)) for _ in range(5_000)]
        start = time.perf_counter()
        count_close_pairs(few, 1.0)
        self.assertLess(time.perf_counter() - start, 0.15, "5,000 points took too long")
        pts = [(rng.uniform(0, 1000), rng.uniform(0, 1000)) for _ in range(100_000)]
        start = time.perf_counter()
        got = count_close_pairs(pts, 1.0)
        took = time.perf_counter() - start
        self.assertLess(took, 2.0)
        # Expected about pi * n^2 / 2 / area: ~15,700; checked against a split reference.
        self.assertTrue(14_000 < got < 17_500, got)

    def test_large_is_exact(self):
        rng = random.Random(5)
        pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(3000)]
        pts += pts[:50]
        self.assertEqual(count_close_pairs(pts, 0.7), reference(pts, 0.7))


if __name__ == "__main__":
    unittest.main()
