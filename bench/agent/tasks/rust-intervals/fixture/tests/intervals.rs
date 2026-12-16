use intervals::IntervalSet;

#[test]
fn insert_one_range() {
    let mut s = IntervalSet::new();
    s.insert(1, 4);
    assert_eq!(s.ranges(), vec![(1, 4)]);
    assert!(s.contains(1));
    assert!(!s.contains(4));
}
