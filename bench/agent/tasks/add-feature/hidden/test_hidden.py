import unittest

from inventory import Inventory


class Hidden(unittest.TestCase):
    def test_low_stock(self):
        inv = Inventory()
        inv.add("washer", 3, 0.05)
        inv.add("bolt", 10, 0.25)
        inv.add("anchor", 1, 2.0)
        inv.add("nut", 5, 0.1)
        self.assertEqual(inv.low_stock(5), ["anchor", "nut", "washer"])
        self.assertEqual(inv.low_stock(0), [])
        self.assertEqual(Inventory().low_stock(10), [])

    def test_low_stock_after_remove(self):
        inv = Inventory()
        inv.add("bolt", 10, 0.25)
        inv.remove("bolt", 8)
        self.assertEqual(inv.low_stock(2), ["bolt"])
        inv.remove("bolt", 2)
        self.assertEqual(inv.low_stock(2), [])


if __name__ == "__main__":
    unittest.main()
