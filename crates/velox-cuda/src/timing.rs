//! GPU time per op from CUDA events (`VELOX_GPU_TIMING=1`). Unlike the synchronizing
//! `--profile-ops` wrapper, events are recorded on the stream around each op, so the GPU runs as
//! it normally would and the totals are kernel time including inter-kernel gaps on the device.
//! The report prints when the backend is dropped.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;

use crate::ffi;

#[derive(Default)]
struct State {
    /// (op, start, end) not yet read back.
    pending: Vec<(String, *mut c_void, *mut c_void)>,
    /// Per op, every call's time in microseconds.
    totals: BTreeMap<String, Vec<f32>>,
    /// When the current reporting window started (long-running servers print every 10 s).
    window: Option<std::time::Instant>,
}

// SAFETY: events are plain handles used only under the mutex.
unsafe impl Send for State {}

pub(crate) struct Timing(Mutex<State>);

impl Timing {
    pub(crate) fn from_env() -> Option<Timing> {
        std::env::var_os("VELOX_GPU_TIMING").map(|_| Timing(Mutex::new(State::default())))
    }

    fn event() -> *mut c_void {
        let mut e = std::ptr::null_mut();
        // SAFETY: out-pointer to a local. A failed create leaves null, which record ignores.
        unsafe { ffi::velox_cuda_event_create(&mut e) };
        e
    }

    pub(crate) fn time<T>(&self, op: &str, f: impl FnOnce() -> T) -> T {
        let (a, b) = (Self::event(), Self::event());
        // SAFETY: valid event handles.
        unsafe { ffi::velox_cuda_event_record(a) };
        let r = f();
        unsafe { ffi::velox_cuda_event_record(b) };
        let mut s = self.0.lock().unwrap();
        s.pending.push((op.to_string(), a, b));
        if s.pending.len() >= 4096 {
            Self::flush(&mut s);
            let started = *s.window.get_or_insert_with(std::time::Instant::now);
            if started.elapsed().as_secs() >= 10 {
                Self::report(&mut s);
                s.window = Some(std::time::Instant::now());
            }
        }
        r
    }

    fn flush(s: &mut State) {
        for (op, a, b) in s.pending.drain(..) {
            let mut ms = 0f32;
            // SAFETY: events recorded above; elapsed waits for the end event.
            unsafe {
                ffi::velox_cuda_event_elapsed(a, b, &mut ms);
                ffi::velox_cuda_event_destroy(a);
                ffi::velox_cuda_event_destroy(b);
            }
            s.totals.entry(op).or_default().push(ms * 1e3);
        }
    }
}

impl Drop for Timing {
    fn drop(&mut self) {
        let mut s = self.0.lock().unwrap();
        Self::flush(&mut s);
        Self::report(&mut s);
    }
}

impl Timing {
    /// Prints and clears the totals accumulated so far.
    fn report(s: &mut State) {
        // The median beside the total: a first call (allocation, a cold cache) can outweigh the rest.
        let mut rows: Vec<(&String, f64, usize, f32)> = s
            .totals
            .iter_mut()
            .map(|(op, us)| {
                us.sort_by(f32::total_cmp);
                let sum = us.iter().map(|&x| f64::from(x)).sum::<f64>() / 1e6;
                (op, sum, us.len(), us[us.len() / 2])
            })
            .collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = rows.iter().map(|r| r.1).sum();
        eprintln!("[gpu timing] total {total:.3}s");
        for (op, t, n, median) in rows {
            eprintln!(
                "  {op:<32} {t:>8.3}s {:>5.1}%  {n:>7} calls  {:>8.1} us/call, median {median:.1}",
                100.0 * t / total.max(1e-12),
                1e6 * t / n as f64
            );
        }
        s.totals.clear();
    }
}
