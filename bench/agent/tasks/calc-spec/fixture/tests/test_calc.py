import unittest

from calc import CalcError, evaluate


class TestCalc(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(evaluate("42"), 42)


if __name__ == "__main__":
    unittest.main()
