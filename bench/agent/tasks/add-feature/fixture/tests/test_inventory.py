import unittest

from inventory import Inventory


class InventoryTest(unittest.TestCase):
    def test_add_and_remove(self):
        inv = Inventory()
        inv.add("bolt", 10, 0.25)
        inv.remove("bolt", 4)
        self.assertEqual(inv.quantity("bolt"), 6)
        self.assertAlmostEqual(inv.total_value(), 1.5)

    def test_remove_too_many(self):
        inv = Inventory()
        inv.add("nut", 2, 0.1)
        with self.assertRaises(ValueError):
            inv.remove("nut", 3)


if __name__ == "__main__":
    unittest.main()
