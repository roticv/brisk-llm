"""A small arithmetic evaluator."""


class CalcError(ValueError):
    """A malformed expression or a division by zero; `position` is the 0-based
    index in the text of the character at fault."""

    def __init__(self, message, position):
        super().__init__(f"{message} at {position}")
        self.position = position


def evaluate(text):
    """Evaluates the arithmetic expression `text` and returns its value.

    Tokens: numbers, the operators + - * / ^, and parentheses; spaces may
    appear between tokens (and before and after the expression), never inside
    a number. A number is digits with at most one decimal point, with a digit
    before or after it: "3", "2.5", ".5" and "5." are numbers, "." is not.

    Precedence, from tightest:
      1. parentheses;
      2. ^ (power), right-associative: 2^3^2 is 2^(3^2) = 512;
      3. unary - and + (any number of them, as in --3): -2^2 is -(2^2) = -4,
         and 2^-1 is 0.5 (a unary sign may begin a power's exponent);
      4. * and /, left-associative: 8/4/2 is 1;
      5. binary + and -, left-associative: 5-3-1 is 1.

    / is true division. The result is an int when it is a whole number (4/2
    gives 2, 2.5*2 gives 5, 1e0-like forms are not numbers) and a float
    otherwise (7/2 gives 3.5). Intermediate values may be floats.

    Errors raise CalcError with the position of the character at fault:
      - an empty or all-space text: position 0;
      - a character that cannot begin or continue a token where it stands
        (a letter, a second decimal point in a number, "2 3", "3)"): its index;
      - a "(" never closed, or text that ends where an operand is still
        expected ("1+", "(1+2"): position len(text);
      - division by zero: the index of that "/".
    """
    raise NotImplementedError
