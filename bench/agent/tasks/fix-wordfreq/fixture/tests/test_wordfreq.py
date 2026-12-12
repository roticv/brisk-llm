import unittest

from wordfreq import top_words, words


class WordFreqTest(unittest.TestCase):
    def test_words(self):
        self.assertEqual(words("Hello, world!"), ["hello", "world"])

    def test_newlines_and_double_spaces(self):
        self.assertEqual(words("one  two\nthree"), ["one", "two", "three"])

    def test_top_words(self):
        text = "the cat and the dog and the bird"
        self.assertEqual(top_words(text, 2), [("the", 3), ("and", 2)])


if __name__ == "__main__":
    unittest.main()
