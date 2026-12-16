import unittest

from cache import LRUCache, TTLCache


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class HiddenLRU(unittest.TestCase):
    def test_update_keeps_key_and_makes_it_recent(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)
        c.put("c", 3)
        self.assertEqual(c.get("a"), 10)
        self.assertNotIn("b", c)
        self.assertEqual(c.get("c"), 3)

    def test_many_updates_stay_within_capacity(self):
        c = LRUCache(3)
        for i in range(50):
            c.put("x", i)
        c.put("y", 1)
        c.put("z", 2)
        self.assertEqual(len(c), 3)
        self.assertEqual(c.get("x"), 49)
        self.assertEqual(len(c.items()), 3)
        c.put("w", 3)
        self.assertEqual(sorted(c.keys()), ["w", "x", "z"])

    def test_order_after_update(self):
        c = LRUCache(3)
        c.put("a", 1)
        c.put("b", 2)
        c.put("c", 3)
        c.put("a", 4)
        self.assertEqual(c.keys(), ["a", "c", "b"])
        self.assertEqual(c.items()[0], ("a", 4))


class HiddenTTL(unittest.TestCase):
    def test_expires_exactly_at_ttl(self):
        clock = FakeClock()
        c = TTLCache(4, 10, clock)
        c.put("a", 1)
        clock.now = 9.999
        self.assertEqual(c.get("a"), 1)
        clock.now = 10
        self.assertIsNone(c.get("a"))
        self.assertEqual(c.get("a", "gone"), "gone")

    def test_len_counts_live_entries(self):
        clock = FakeClock()
        c = TTLCache(4, 10, clock)
        c.put("a", 1)
        clock.now = 5
        c.put("b", 2)
        self.assertEqual(len(c), 2)
        clock.now = 10
        self.assertEqual(len(c), 1)
        clock.now = 15
        self.assertEqual(len(c), 0)

    def test_put_again_restarts_the_clock(self):
        clock = FakeClock()
        c = TTLCache(2, 10, clock)
        c.put("a", 1)
        clock.now = 8
        c.put("a", 2)
        clock.now = 12
        self.assertEqual(c.get("a"), 2)
        self.assertEqual(len(c), 1)


if __name__ == "__main__":
    unittest.main()
