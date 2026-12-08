//! `std::partial_sort` as libc++ (the C++ engine's standard library on
//! macOS) implements it: a heap of the first `middle` elements, the rest
//! sifted through it, then the heap sorted. Where the comparison is not a
//! total order (the sampler's logits, equal values in any order) the order of
//! the equal elements is the algorithm's, so sampling with a seed reproduces
//! the C++ engine's choices only with the same algorithm.

/// libc++ `__sift_down`.
fn sift_down<T: Copy>(v: &mut [T], less: &mut impl FnMut(&T, &T) -> bool, len: usize, start: usize) {
    let mut start = start;
    let mut child = start;
    if len < 2 || (len - 2) / 2 < child {
        return;
    }
    child = 2 * child + 1;
    if child + 1 < len && less(&v[child], &v[child + 1]) {
        child += 1; // right-child exists and is greater than left-child
    }
    if less(&v[child], &v[start]) {
        return; // in heap-order: start is larger than its largest child
    }
    let top = v[start];
    loop {
        // not in heap-order: swap the parent with its largest child
        v[start] = v[child];
        start = child;
        if (len - 2) / 2 < child {
            break;
        }
        child = 2 * child + 1;
        if child + 1 < len && less(&v[child], &v[child + 1]) {
            child += 1;
        }
        if less(&v[child], &top) {
            break;
        }
    }
    v[start] = top;
}

/// libc++ `__floyd_sift_down`: the hole at the root moved down to a leaf.
fn floyd_sift_down<T: Copy>(v: &mut [T], less: &mut impl FnMut(&T, &T) -> bool, len: usize) -> usize {
    let mut hole = 0;
    let mut child_i = 0;
    let mut child = 0;
    loop {
        child_i += child + 1;
        child = 2 * child + 1;
        if child + 1 < len && less(&v[child_i], &v[child_i + 1]) {
            child_i += 1;
            child += 1;
        }
        v[hole] = v[child_i];
        hole = child_i;
        if child > (len - 2) / 2 {
            return hole;
        }
    }
}

/// libc++ `__sift_up` over [0, last) with `len` elements.
fn sift_up<T: Copy>(v: &mut [T], last: usize, less: &mut impl FnMut(&T, &T) -> bool, len: usize) {
    if len > 1 {
        let mut len = (len - 2) / 2;
        let mut ptr = len;
        let mut last = last - 1;
        if less(&v[ptr], &v[last]) {
            let t = v[last];
            loop {
                v[last] = v[ptr];
                last = ptr;
                if len == 0 {
                    break;
                }
                len = (len - 1) / 2;
                ptr = len;
                if !less(&v[ptr], &t) {
                    break;
                }
            }
            v[last] = t;
        }
    }
}

/// libc++ `__pop_heap` of [0, last) with `len` elements.
fn pop_heap<T: Copy>(v: &mut [T], last: usize, less: &mut impl FnMut(&T, &T) -> bool, len: usize) {
    if len > 1 {
        let top = v[0];
        let hole = floyd_sift_down(v, less, len);
        let last = last - 1;
        if hole == last {
            v[hole] = top;
        } else {
            v[hole] = v[last];
            v[last] = top;
            sift_up(v, hole + 1, less, hole + 1);
        }
    }
}

/// `std::partial_sort(v.begin(), v.begin() + middle, v.end(), less)`.
pub fn partial_sort<T: Copy>(v: &mut [T], middle: usize, mut less: impl FnMut(&T, &T) -> bool) {
    if middle == 0 {
        return;
    }
    let len = middle;
    // make_heap
    if len > 1 {
        let mut start = (len - 2) / 2;
        loop {
            sift_down(v, &mut less, len, start);
            if start == 0 {
                break;
            }
            start -= 1;
        }
    }
    for i in middle..v.len() {
        if less(&v[i], &v[0]) {
            v.swap(i, 0);
            sift_down(v, &mut less, len, 0);
        }
    }
    // sort_heap
    let mut n = len;
    let mut last = middle;
    while n > 1 {
        pop_heap(v, last, &mut less, n);
        last -= 1;
        n -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_the_smallest_prefix() {
        let mut state = 12345u64;
        for len in 0..60 {
            for middle in 0..=len {
                let v: Vec<u32> = (0..len)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (state >> 59) as u32
                    })
                    .collect();
                let mut got = v.clone();
                partial_sort(&mut got, middle, |a, b| a < b);
                let mut want = v.clone();
                want.sort();
                assert_eq!(&got[..middle], &want[..middle]);
                let mut rest = got.clone();
                rest.sort();
                assert_eq!(rest, want); // a permutation
            }
        }
    }
}
