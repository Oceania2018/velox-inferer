//! Device memory of side models (ASR, rerankers, embeddings, matching) that wait in system RAM
//! while unused: `park` / `unpark`. The chat model's memory is sized at startup with every side
//! model resident, so what they leave behind is spare: its owner (the expert cache) may borrow
//! up to [`spare`] bytes, and gives them back before a model returns.
//!
//! A returning model holds a [`Claim`] from before it allocates until it has its memory: the
//! claim lowers [`spare`], the borrower sees it owes ([`overdrawn`]), frees chunks and reports
//! its new holding with [`set_borrowed`]. So at no time do the two together exceed what was
//! measured at startup (under WDDM a full card spills to system memory: multi-second stalls).

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

type Waker = Arc<dyn Fn() + Send + Sync>;

struct Room {
    /// Bytes parked models left.
    parked: u64,
    /// Of those, bytes that returning models are about to take.
    claimed: u64,
    /// Bytes the borrower holds.
    borrowed: u64,
    waker: Option<Waker>,
}

static ROOM: Mutex<Room> = Mutex::new(Room { parked: 0, claimed: 0, borrowed: 0, waker: None });
static CHANGED: Condvar = Condvar::new();

fn room() -> MutexGuard<'static, Room> {
    // The counters stay consistent whatever a panicking holder was doing.
    ROOM.lock().unwrap_or_else(|e| e.into_inner())
}

/// A side model moved `bytes` of weights from device memory to system RAM.
pub fn parked(bytes: u64) {
    room().parked += bytes;
}

/// A side model brought `bytes` of parked weights back to device memory.
pub fn unparked(bytes: u64) {
    let mut r = room();
    r.parked = r.parked.saturating_sub(bytes);
}

/// Bytes of device memory parked side models will want back.
pub fn bytes() -> u64 {
    room().parked
}

/// Bytes the borrower may hold now.
pub fn spare() -> u64 {
    let r = room();
    r.parked.saturating_sub(r.claimed)
}

/// Bytes the borrower holds.
pub fn borrowed() -> u64 {
    room().borrowed
}

/// The borrower holds `bytes` now.
pub fn set_borrowed(bytes: u64) {
    room().borrowed = bytes;
    CHANGED.notify_all();
}

/// Whether the borrower must give memory back.
pub fn overdrawn() -> bool {
    let r = room();
    r.borrowed > r.parked.saturating_sub(r.claimed)
}

/// `waker` runs when a claim leaves the borrower overdrawn, on the claiming thread: it makes the
/// borrower's thread look at [`overdrawn`]. `None`: the borrower is gone.
pub fn set_waker(waker: Option<Waker>) {
    room().waker = waker;
}

/// A returning model's hold on `bytes` of the room; ends when dropped, after [`unparked`].
pub struct Claim(u64);

pub fn claim(bytes: u64) -> Claim {
    let waker = {
        let mut r = room();
        r.claimed += bytes;
        let owes = r.borrowed > r.parked.saturating_sub(r.claimed);
        r.waker.clone().filter(|_| owes)
    };
    if let Some(w) = waker {
        w();
    }
    Claim(bytes)
}

impl Claim {
    /// Waits until the borrower has given back what the claim needs; false after `limit`.
    pub fn wait(&self, limit: Duration) -> bool {
        let end = Instant::now() + limit;
        let mut r = room();
        while r.borrowed > r.parked.saturating_sub(r.claimed) {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            r = CHANGED.wait_timeout(r, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        true
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut r = room();
        r.claimed = r.claimed.saturating_sub(self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test: the room is the process's.
    #[test]
    fn a_claim_gets_its_memory_back_before_the_model_returns() {
        parked(100);
        assert_eq!((bytes(), spare(), overdrawn()), (100, 100, false));
        set_borrowed(90);
        let (tx, rx) = std::sync::mpsc::channel();
        set_waker(Some(Arc::new(move || tx.send(()).unwrap())));
        let borrower = std::thread::spawn(move || {
            rx.recv().unwrap();
            assert!(overdrawn());
            set_borrowed(spare());
        });
        let c = claim(60);
        assert!(c.wait(Duration::from_secs(5)));
        borrower.join().unwrap();
        assert_eq!((spare(), borrowed()), (40, 40));
        unparked(60);
        drop(c);
        assert_eq!((bytes(), spare(), overdrawn()), (40, 40, false));

        // Nobody answers: the claim gives up, and its hold ends with it.
        set_waker(None);
        let c = claim(10);
        assert!(!c.wait(Duration::from_millis(5)));
        drop(c);
        assert!(!overdrawn());

        // Counters saturate instead of wrapping.
        set_borrowed(0);
        unparked(1000);
        assert_eq!((bytes(), spare()), (0, 0));
    }
}
