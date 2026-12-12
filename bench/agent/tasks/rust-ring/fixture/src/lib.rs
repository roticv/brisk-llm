//! A fixed-capacity ring buffer that overwrites its oldest element when full.

pub struct Ring<T> {
    slots: Vec<Option<T>>,
    /// Index of the oldest element.
    head: usize,
    len: usize,
}

impl<T> Ring<T> {
    /// A ring holding at most `capacity` elements (at least 1).
    pub fn new(capacity: usize) -> Ring<T> {
        assert!(capacity > 0, "capacity must be at least 1");
        Ring {
            slots: (0..capacity).map(|_| None).collect(),
            head: 0,
            len: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends `value`; when the ring is full the oldest element is dropped
    /// and returned.
    pub fn push(&mut self, value: T) -> Option<T> {
        let tail = (self.head + self.len) % self.capacity();
        if self.len < self.capacity() {
            self.slots[tail] = Some(value);
            self.len += 1;
            None
        } else {
            let old = self.slots[tail].replace(value);
            self.head += 1;
            old
        }
    }

    /// Removes and returns the oldest element.
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let value = self.slots[self.head].take();
        self.head = (self.head + 1) % self.capacity();
        self.len -= 1;
        value
    }

    /// The elements from oldest to newest.
    pub fn iter(&self) -> impl Iterator<Item = &T> + '_ {
        (0..self.len).map(move |i| self.slots[self.head + i].as_ref().unwrap())
    }
}
