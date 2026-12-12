"""A small stock-keeping module."""


class Inventory:
    def __init__(self):
        self._items = {}  # name -> (quantity, unit_price)

    def add(self, name, quantity, unit_price):
        """Adds `quantity` units of `name`; the latest unit price is kept."""
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        held, _ = self._items.get(name, (0, unit_price))
        self._items[name] = (held + quantity, unit_price)

    def remove(self, name, quantity):
        """Removes `quantity` units of `name`; KeyError if it is not held,
        ValueError if fewer units are held."""
        held, price = self._items[name]
        if quantity > held:
            raise ValueError(f"only {held} of {name} held")
        if quantity == held:
            del self._items[name]
        else:
            self._items[name] = (held - quantity, price)

    def quantity(self, name):
        return self._items.get(name, (0, 0))[0]

    def total_value(self):
        return sum(q * p for q, p in self._items.values())
