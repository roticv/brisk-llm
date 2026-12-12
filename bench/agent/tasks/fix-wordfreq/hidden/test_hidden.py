import unittest

from wordfreq import top_words, words


class Hidden(unittest.TestCase):
    def test_whitespace(self):
        self.assertEqual(words(" a\tb \n\n c  "), ["a", "b", "c"])

    def test_punctuation_only_tokens_are_dropped(self):
        self.assertEqual(words("wait ... what ?"), ["wait", "what"])

    def test_ties_alphabetical(self):
        self.assertEqual(top_words("b a c b a c d", 3), [("a", 2), ("b", 2), ("c", 2)])

    def test_empty(self):
        self.assertEqual(top_words("", 3), [])
        self.assertEqual(words(""), [])


if __name__ == "__main__":
    unittest.main()
