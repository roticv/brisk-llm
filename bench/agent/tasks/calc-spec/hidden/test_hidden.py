import unittest

from calc import CalcError, evaluate


class Hidden(unittest.TestCase):
    def check(self, text, value):
        got = evaluate(text)
        self.assertEqual(got, value, text)
        self.assertIs(type(got), type(value), text)

    def error(self, text, position):
        with self.assertRaises(CalcError, msg=text) as cm:
            evaluate(text)
        self.assertEqual(cm.exception.position, position, text)
        self.assertIsInstance(cm.exception, ValueError)

    def test_numbers(self):
        self.check("3", 3)
        self.check("2.5", 2.5)
        self.check(".5", 0.5)
        self.check("5.", 5)
        self.check("  7  ", 7)

    def test_precedence(self):
        self.check("1+2*3", 7)
        self.check("(1+2)*3", 9)
        self.check("2^3^2", 512)
        self.check("-2^2", -4)
        self.check("2^-1", 0.5)
        self.check("--3", 3)
        self.check("-+-3", 3)
        self.check("8/4/2", 1)
        self.check("5-3-1", 1)
        self.check("2*-3", -6)
        self.check("(2^2)^3", 64)
        self.check("-(1+2)*2", -6)

    def test_results(self):
        self.check("4/2", 2)
        self.check("2.5*2", 5)
        self.check("7/2", 3.5)
        self.check("0.1+0.2", 0.1 + 0.2)
        self.check("1 + 2 * ( 3 - 1 ) / 4", 2)

    def test_errors(self):
        self.error("", 0)
        self.error("   ", 0)
        self.error("1+", 2)
        self.error("(1+2", 4)
        self.error("1+a", 2)
        self.error("1.2.3", 3)
        self.error("2 3", 2)
        self.error("3)", 1)
        self.error("4/(2-2)", 1)
        self.error("1/0+5", 1)
        self.error(".", 0)
        self.error("()", 1)
        self.error("2*", 2)


if __name__ == "__main__":
    unittest.main()
