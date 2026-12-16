import unittest

from cache import LRUCache, TTLCache


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TestLRU(unittest.TestCase):
    def test_get_and_put(self):
        c = LRUCache(2)
        c.put("a", 1)
        self.assertEqual(c.get("a"), 1)
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("b", 0), 0)

    def test_evicts_least_recently_used(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")
        c.put("c", 3)
        self.assertIn("a", c)
        self.assertNotIn("b", c)
        self.assertEqual(c.keys(), ["c", "a"])

    def test_capacity_must_be_positive(self):
        with self.assertRaises(ValueError):
            LRUCache(0)


class TestTTL(unittest.TestCase):
    def test_fresh_and_expired(self):
        clock = FakeClock()
        c = TTLCache(4, 10, clock)
        c.put("a", 1)
        clock.now = 5
        self.assertEqual(c.get("a"), 1)
        clock.now = 30
        self.assertIsNone(c.get("a"))


if __name__ == "__main__":
    unittest.main()
