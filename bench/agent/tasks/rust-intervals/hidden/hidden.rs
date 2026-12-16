use intervals::IntervalSet;

fn set(ranges: &[(i64, i64)]) -> IntervalSet {
    let mut s = IntervalSet::new();
    for &(a, b) in ranges {
        s.insert(a, b);
    }
    s
}

#[test]
fn hidden_merges_overlapping_and_touching() {
    assert_eq!(set(&[(1, 3), (3, 5)]).ranges(), vec![(1, 5)]);
    assert_eq!(set(&[(1, 3), (2, 6)]).ranges(), vec![(1, 6)]);
    assert_eq!(set(&[(5, 7), (1, 2)]).ranges(), vec![(1, 2), (5, 7)]);
    assert_eq!(set(&[(1, 2), (4, 5), (7, 8), (2, 7)]).ranges(), vec![(1, 8)]);
    assert_eq!(set(&[(1, 10), (3, 4)]).ranges(), vec![(1, 10)]);
    assert_eq!(set(&[(3, 4), (1, 10)]).ranges(), vec![(1, 10)]);
    assert_eq!(set(&[(1, 2), (3, 4)]).ranges(), vec![(1, 2), (3, 4)]);
}

#[test]
fn hidden_empty_ranges_change_nothing() {
    let mut s = set(&[(1, 3)]);
    s.insert(5, 5);
    s.insert(9, 2);
    assert_eq!(s.ranges(), vec![(1, 3)]);
    s.remove(2, 2);
    s.remove(3, 1);
    assert_eq!(s.ranges(), vec![(1, 3)]);
    assert_eq!(IntervalSet::new().ranges(), vec![]);
    assert_eq!(IntervalSet::new().count(), 0);
}

#[test]
fn hidden_remove_splits_and_trims() {
    let mut s = set(&[(0, 10)]);
    s.remove(3, 5);
    assert_eq!(s.ranges(), vec![(0, 3), (5, 10)]);
    s.remove(-5, 1);
    assert_eq!(s.ranges(), vec![(1, 3), (5, 10)]);
    s.remove(8, 20);
    assert_eq!(s.ranges(), vec![(1, 3), (5, 8)]);
    s.remove(2, 6);
    assert_eq!(s.ranges(), vec![(1, 2), (6, 8)]);
    s.remove(0, 100);
    assert_eq!(s.ranges(), vec![]);
    let mut t = set(&[(1, 3), (5, 7)]);
    t.remove(3, 5);
    assert_eq!(t.ranges(), vec![(1, 3), (5, 7)]);
}

#[test]
fn hidden_contains_and_count() {
    let s = set(&[(-3, 0), (2, 4)]);
    assert!(s.contains(-3) && s.contains(-1) && s.contains(3));
    assert!(!s.contains(0) && !s.contains(1) && !s.contains(4) && !s.contains(-4));
    assert_eq!(s.count(), 5);
    let all = set(&[(i64::MIN, i64::MAX)]);
    assert_eq!(all.count(), u64::MAX);
    assert!(all.contains(i64::MIN) && !all.contains(i64::MAX));
}

#[test]
fn hidden_intersection() {
    let a = set(&[(0, 5), (10, 15), (20, 25)]);
    let b = set(&[(3, 12), (14, 21), (30, 40)]);
    assert_eq!(a.intersection(&b).ranges(), vec![(3, 5), (10, 12), (14, 15), (20, 21)]);
    assert_eq!(b.intersection(&a), a.intersection(&b));
    assert_eq!(a.intersection(&IntervalSet::new()).ranges(), vec![]);
    let touching = set(&[(0, 3)]).intersection(&set(&[(3, 6)]));
    assert_eq!(touching.ranges(), vec![]);
}

#[test]
fn hidden_matches_a_model() {
    // Against a plain set of values on a small universe, with a fixed pseudo-random sequence.
    let mut s = IntervalSet::new();
    let mut model = [false; 64];
    let mut x: u64 = 0x2545F4914F6CDD1D;
    for _ in 0..2000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let a = (x % 64) as i64;
        let b = ((x >> 8) % 64) as i64;
        let (lo, hi) = (a.min(b), a.max(b) + (x >> 20) as i64 % 3);
        let hi = hi.min(64);
        if (x >> 30) % 3 == 0 {
            s.remove(lo, hi);
            for v in lo..hi {
                model[v as usize] = false;
            }
        } else {
            s.insert(lo, hi);
            for v in lo..hi {
                model[v as usize] = true;
            }
        }
        for v in 0..64 {
            assert_eq!(s.contains(v), model[v as usize]);
        }
        let r = s.ranges();
        for w in r.windows(2) {
            assert!(w[0].1 < w[1].0, "ranges must be disjoint and not touching: {r:?}");
        }
        for &(a, b) in &r {
            assert!(a < b);
        }
        assert_eq!(s.count(), model.iter().filter(|&&m| m).count() as u64);
    }
}
