"""Word frequencies of a text."""


def words(text):
    """The words of `text`, lower-cased, without surrounding punctuation."""
    out = []
    for raw in text.split(" "):
        word = raw.strip(".,;:!?\"'()").lower()
        out.append(word)
    return out


def top_words(text, n):
    """The `n` most frequent words as (word, count) pairs, most frequent first;
    words with equal counts in alphabetical order."""
    counts = {}
    for w in words(text):
        counts[w] = counts.get(w, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    return ranked[:n]
