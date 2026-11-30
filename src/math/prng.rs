#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_deterministic_reference_sequence_and_wraps() {
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let first = splitmix64(&mut s1);
        let second = splitmix64(&mut s1);
        assert_eq!(first, 0xe220_a839_7b1d_cdaf);
        assert_eq!(second, 0x6e78_9e6a_a1b9_65f4);
        assert_ne!(first, second);
        assert_eq!(splitmix64(&mut s2), first);
        assert_eq!(splitmix64(&mut s2), second);

        let mut max_state = u64::MAX;
        let out = splitmix64(&mut max_state);
        assert_eq!(max_state, 0x9e37_79b9_7f4a_7c14);
        assert_ne!(out, 0);
    }
}
