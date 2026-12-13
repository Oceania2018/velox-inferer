//! Device memory that side models parked in system RAM (ASR, rerankers: `park` / `unpark`) take
//! back when they are next used. The chat model's attention pool, sized at startup, leaves this
//! much free, so an unpark finds room instead of filling the card (under WDDM a full card spills to system memory: multi-second stalls).

use std::sync::atomic::{AtomicU64, Ordering};

static PARKED: AtomicU64 = AtomicU64::new(0);

/// A side model moved `bytes` of weights from device memory to system RAM.
pub fn parked(bytes: u64) {
    PARKED.fetch_add(bytes, Ordering::Relaxed);
}

/// A side model brought `bytes` of parked weights back to device memory.
pub fn unparked(bytes: u64) {
    let mut v = PARKED.load(Ordering::Relaxed);
    while let Err(now) =
        PARKED.compare_exchange_weak(v, v.saturating_sub(bytes), Ordering::Relaxed, Ordering::Relaxed)
    {
        v = now;
    }
}

/// Bytes of device memory parked side models will want back.
pub fn bytes() -> u64 {
    PARKED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    #[test]
    fn counts_and_never_goes_negative() {
        let base = super::bytes();
        super::parked(100);
        assert_eq!(super::bytes(), base + 100);
        super::unparked(40);
        assert_eq!(super::bytes(), base + 60);
        super::unparked(60);
        assert_eq!(super::bytes(), base);
        // Saturates instead of wrapping.
        super::unparked(base + 1);
        assert_eq!(super::bytes(), 0);
    }
}
