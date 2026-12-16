"""A least-recently-used cache."""


class _Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    """Holds at most `capacity` entries. Putting a new key into a full cache
    evicts the least recently used entry. Both `get` and `put` of a key make it
    the most recently used; `put` of a key already held replaces its value."""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._map = {}
        # Sentinels: head.next is the most recently used node, tail.prev the least.
        self._head = _Node(None, None)
        self._tail = _Node(None, None)
        self._head.next = self._tail
        self._tail.prev = self._head

    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = node.next = None

    def _push_front(self, node):
        node.prev = self._head
        node.next = self._head.next
        self._head.next.prev = node
        self._head.next = node

    def get(self, key, default=None):
        """The value for `key` (making it the most recently used), or `default`."""
        node = self._map.get(key)
        if node is None:
            return default
        self._unlink(node)
        self._push_front(node)
        return node.value

    def put(self, key, value):
        """Sets the value for `key`, evicting the least recently used entry if
        the cache would otherwise hold more than `capacity` entries."""
        node = _Node(key, value)
        self._map[key] = node
        self._push_front(node)
        if len(self._map) > self.capacity:
            lru = self._tail.prev
            self._unlink(lru)
            del self._map[lru.key]

    def items(self):
        """(key, value) pairs, most recently used first, without changing the order."""
        out = []
        node = self._head.next
        while node is not self._tail:
            out.append((node.key, node.value))
            node = node.next
        return out

    def keys(self):
        """Keys, most recently used first."""
        return [k for k, _ in self.items()]

    def __len__(self):
        return len(self._map)

    def __contains__(self, key):
        return key in self._map
