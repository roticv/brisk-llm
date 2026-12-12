import ast
import unittest

import report
from report import by_product, by_region, units_by_product


class Hidden(unittest.TestCase):
    def test_helper_and_no_duplication(self):
        source = open(report.__file__).read()
        tree = ast.parse(source)
        functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
        self.assertIn("summarize", functions)
        # the row format and the TOTAL line are each written once
        self.assertEqual(source.count("<12}"), 2, "the row format and the total's, once each")
        self.assertEqual(source.count("'TOTAL'") + source.count('"TOTAL"'), 1)
        for name in ("by_region", "by_product", "units_by_product"):
            called = {n.func.id for n in ast.walk(functions[name])
                      if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            self.assertIn("summarize", called, name)

    def test_summarize(self):
        self.assertEqual(report.summarize({"b": 1, "a": 2.5}),
                         "a                  2.50\nb                  1.00\nTOTAL              3.50")
        self.assertEqual(report.summarize({}), "TOTAL              0.00")

    def test_same_output(self):
        records = [("east", "gizmo", 2, 1.25), ("west", "gizmo", 1, 1.25), ("east", "thingamajiggery", 5, 0.5)]
        self.assertEqual(by_region(records), "east               5.00\nwest               1.25\nTOTAL              6.25")
        self.assertEqual(by_product(records), "gizmo              3.75\nthingamajig~       2.50\nTOTAL              6.25")
        self.assertEqual(units_by_product(records),
                         "gizmo              3.00\nthingamajig~       5.00\nTOTAL              8.00")


if __name__ == "__main__":
    unittest.main()
