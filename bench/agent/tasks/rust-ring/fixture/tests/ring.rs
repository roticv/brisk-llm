use ring::Ring;

#[test]
fn fifo() {
    let mut r = Ring::new(3);
    r.push(1);
    r.push(2);
    assert_eq!(r.pop(), Some(1));
    assert_eq!(r.pop(), Some(2));
    assert_eq!(r.pop(), None);
}

#[test]
fn overwrites_the_oldest() {
    let mut r = Ring::new(3);
    for i in 1..=3 {
        assert_eq!(r.push(i), None);
    }
    assert_eq!(r.push(4), Some(1));
    assert_eq!(r.push(5), Some(2));
    assert_eq!(r.iter().copied().collect::<Vec<_>>(), vec![3, 4, 5]);
}
