import unittest

from roman import from_roman, to_roman


class Hidden(unittest.TestCase):
    def test_values(self):
        for n, s in [(1, "I"), (4, "IV"), (9, "IX"), (14, "XIV"), (40, "XL"), (90, "XC"),
                     (400, "CD"), (900, "CM"), (2024, "MMXXIV"), (3999, "MMMCMXCIX")]:
            self.assertEqual(to_roman(n), s)
            self.assertEqual(from_roman(s), n)

    def test_round_trip(self):
        for n in range(1, 4000):
            self.assertEqual(from_roman(to_roman(n)), n)

    def test_out_of_range(self):
        for n in (0, -1, 4000):
            with self.assertRaises(ValueError):
                to_roman(n)
        for n in (1.0, "5", True):
            with self.assertRaises(TypeError):
                to_roman(n)

    def test_invalid_numerals(self):
        for s in ("IIII", "IC", "VX", "MMMM", "", "iv", " X", "IIV", "XM", "VV", "ABC"):
            with self.assertRaises(ValueError, msg=s):
                from_roman(s)


if __name__ == "__main__":
    unittest.main()
