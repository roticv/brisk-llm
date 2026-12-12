import unittest

from report import by_product, by_region, units_by_product

RECORDS = [
    ("north", "widget", 3, 2.5),
    ("south", "widget", 1, 2.5),
    ("north", "extraordinarily-long-name", 2, 10.0),
]


class ReportTest(unittest.TestCase):
    def test_by_region(self):
        self.assertEqual(
            by_region(RECORDS),
            "north             27.50\nsouth              2.50\nTOTAL             30.00",
        )

    def test_by_product(self):
        self.assertEqual(
            by_product(RECORDS),
            "extraordina~      20.00\nwidget            10.00\nTOTAL             30.00",
        )

    def test_units(self):
        self.assertEqual(
            units_by_product(RECORDS),
            "extraordina~       2.00\nwidget             4.00\nTOTAL              6.00",
        )


if __name__ == "__main__":
    unittest.main()
