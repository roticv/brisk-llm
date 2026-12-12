use ring::Ring;

#[test]
fn many_wraps() {
    let mut r = Ring::new(4);
    for i in 0..1000 {
        let dropped = r.push(i);
        assert_eq!(dropped, if i >= 4 { Some(i - 4) } else { None });
        assert_eq!(r.len(), (i + 1).min(4));
        let want: Vec<_> = ((i + 1).saturating_sub(4)..=i).collect();
        assert_eq!(r.iter().copied().collect::<Vec<_>>(), want);
    }
    assert_eq!(r.pop(), Some(996));
    r.push(1000);
    r.push(1001);
    assert_eq!(r.iter().copied().collect::<Vec<_>>(), vec![998, 999, 1000, 1001]);
}

#[test]
fn capacity_one() {
    let mut r = Ring::new(1);
    assert_eq!(r.push('a'), None);
    assert_eq!(r.push('b'), Some('a'));
    assert_eq!(r.iter().collect::<Vec<_>>(), vec![&'b']);
    assert_eq!(r.pop(), Some('b'));
    assert!(r.is_empty());
}
