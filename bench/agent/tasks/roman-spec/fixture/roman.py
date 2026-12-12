"""Roman numerals."""


def to_roman(n):
    """The Roman numeral for the integer `n`, 1 <= n <= 3999, in the standard
    subtractive form (4 is "IV", 9 "IX", 40 "XL", 90 "XC", 400 "CD", 900 "CM").
    Raises ValueError for any other value, and TypeError if `n` is not an int
    (bool included)."""
    raise NotImplementedError


def from_roman(s):
    """The integer that the Roman numeral `s` stands for. Only numerals in the
    standard form that to_roman produces are accepted (upper case, no
    surrounding spaces): anything else, such as "IIII", "IC", "VX", "MMMM", ""
    or "iv", raises ValueError. from_roman(to_roman(n)) == n for every valid n."""
    raise NotImplementedError
