"""Close pairs of points in the plane."""


def count_close_pairs(points, d):
    """How many pairs of points (i < j) are at most `d` apart.

    `points` is a list of (x, y) pairs of floats; `d` is a float >= 0. Two
    points count when (xi - xj)^2 + (yi - yj)^2 <= d^2, computed in floats
    exactly as written here; a repeated point pairs with each of its copies.
    """
    n = len(points)
    dd = d * d
    count = 0
    for i in range(n):
        xi, yi = points[i]
        for j in range(i + 1, n):
            xj, yj = points[j]
            dx = xi - xj
            dy = yi - yj
            if dx * dx + dy * dy <= dd:
                count += 1
    return count
