//! A set of integers stored as disjoint half-open ranges.

/// A set of i64 values, kept as sorted, disjoint, non-adjacent half-open
/// ranges `[start, end)` with `start < end`: two ranges that overlap or touch
/// (`[1, 3)` and `[3, 5)`) are always stored as one (`[1, 5)`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct IntervalSet {
    ranges: Vec<(i64, i64)>,
}

impl IntervalSet {
    /// An empty set.
    pub fn new() -> Self {
        IntervalSet { ranges: Vec::new() }
    }

    /// Adds every value in `[start, end)`. An empty range (`start >= end`)
    /// changes nothing. Ranges it overlaps or touches are merged with it.
    pub fn insert(&mut self, start: i64, end: i64) {
        let _ = (start, end);
        todo!()
    }

    /// Removes every value in `[start, end)`. An empty range changes nothing.
    /// A stored range that extends past both ends is split in two.
    pub fn remove(&mut self, start: i64, end: i64) {
        let _ = (start, end);
        todo!()
    }

    /// Whether `value` is in the set.
    pub fn contains(&self, value: i64) -> bool {
        let _ = value;
        todo!()
    }

    /// The stored ranges, in increasing order.
    pub fn ranges(&self) -> Vec<(i64, i64)> {
        todo!()
    }

    /// How many values the set holds (the ranges' total length), as a u64:
    /// the full i64 range does not fit in an i64.
    pub fn count(&self) -> u64 {
        todo!()
    }

    /// The values in both `self` and `other`.
    pub fn intersection(&self, other: &IntervalSet) -> IntervalSet {
        let _ = other;
        todo!()
    }
}
